"""Módulo narration, fila de narração com retomada (Task 7).

Divide o roteiro em blocos (parágrafos), narra em ordem, e persiste o progresso
num manifest (`out/.manifest.json`) + um WAV por bloco. Garante:

- **Idempotência:** blocos já prontos não são re-narrados na 2ª execução.
- **Retomada:** falha parcial retoma do ponto exato da falha.
- **Fingerprint:** se o script ou a voz mudam, a fila é invalidada, então nunca
  se mistura áudio de roteiros ou vozes diferentes.

O manifest é gravado após cada bloco (crash safety): se cair no meio, o que
já terminou fica registrado.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from voice_clone.security import validate_script
from voice_clone.synthesis import Synthesizer

__all__ = [
    "CHARS_PER_SECOND",
    "BlockResult",
    "NarrationCancelledError",
    "NarrationControl",
    "NarrationQueue",
    "preview_script",
    "sanitize_for_tts",
    "script_fingerprint",
    "split_blocks",
]

_MANIFEST_NAME = ".manifest.json"

# Medido no motor real (XTTS-v2, voz "minha-voz", pt-BR): 186 caracteres
# produziram 23,99 s de áudio ≈ 7,75 chars/s. É uma estimativa para o corte
# por tempo; a duração final depende da voz, do texto e da velocidade aplicada
# na exportação (que acontece depois do corte).
CHARS_PER_SECOND = 7.75


class NarrationCancelledError(Exception):
    """Sinaliza cancelamento cooperativo no meio de uma narração."""


class NarrationControl(Protocol):
    """Gancho chamado antes de narrar cada bloco.

    Pode bloquear (pausa) e/ou levantar `NarrationCancelledError` (cancelamento).
    O domínio não conhece threads; isso fica com a camada web.
    """

    def before_block(self, index: int) -> None: ...


def sanitize_for_tts(text: str) -> str:
    """Toda pontuação vira pausa falável; nada que o XTTS leia como palavra.

    Medido no motor real (XTTS-v2, CPU): o mesmo texto com dois pontos no meio
    da frase custou 6.081 ms a mais numa narração de 95 caracteres, e o ponto
    final sozinho, 650 ms. O modelo não usa o ponto como prosódia - ele o fala
    ou paga uma pausa enorme por ele. Por isso o ponto vira vírgula: mesma
    quebra de frase, nenhuma palavra a mais.

    Sobram os casos que a vírgula resolve sozinha: "3.14" → "3,14" (vírgula
    decimal, o jeito de escrever em português), "1.000" → "1000" (separador de
    milhar; com vírgula seria lido "um vírgula zero zero zero") e "Dr." →
    "Dr," (a leitura "doutor" não muda). Vírgula no fim do bloco sai porque o
    bloco é tocado sozinho e terminaria com a entonação suspensa de quem não
    terminou a frase.

    Travessões e meias-riscas (U+2014, U+2013, U+2015, U+2012) seguem a mesma
    regra do ponto: viram vírgula. Caso real que motivou: um roteiro com
    travessões produzia blocos com chiado/
    ruído no lugar da fala, sem exceção nenhuma. O tokenizer do XTTS-v2 não
    vocaliza esses glifos com segurança: viram tokens fora de distribuição, e
    tokens assim são gatilho conhecido de degeneração do decoder GPT (ele
    desvia para ruído em vez de fala, de forma intermitente). A vírgula dá a
    pausa que o travessão representa, com um token que o modelo conhece.

    A rede de segurança final descarta todo caractere que o XTTS não vocaliza
    com segurança: emoji, símbolos (@ # $ % < > | barra invertida /), controles,
    formatos (zero-width, que sobrevivem a copy-paste de páginas web), aspas
    tipográficas e afins. O que sobra vira espaço; nada do que o modelo precisa
    para falar (letras, dígitos e a pontuação falável do bloco) é afetado.
    """
    # NFC compõe acentos que chegam decompostos (e + U+0301 → é): o tokenizer
    # conhece o glifo composto; a sequência decomposta custa dois tokens e
    # aumenta a chance de alucinação.
    t = unicodedata.normalize("NFC", text)
    t = t.replace("\u00a0", " ")  # NBSP de copy-paste vira espaço comum
    # Zero-width (ZWSP/ZWNJ/ZWJ/BOM/marcas) sai por completo, não vira espaço:
    # dentro de uma palavra, virar espaço a quebraria ao meio.
    t = re.sub(r"[\u200b\u200c\u200d\u2060\u200e\u200f\ufeff]", "", t)
    t = t.replace("\u2014", ",")  # travessão: pausa de vírgula, não token estranho
    t = t.replace("\u2013", ",")  # meia-risca
    t = t.replace("\u2015", ",")  # barra horizontal
    t = t.replace("\u2012", ",")  # traço figural
    t = t.replace("\u2026", ",")  # ellipsis unicode
    t = re.sub(r"\.{2,}", ",", t)  # "..", "..." → vírgula
    t = re.sub(r"(?<!\w)\.(?!\w)", " ", t)  # ponto solto (não adjacente a palavra)
    # Milhar antes da troca geral: com vírgula "1.000" viraria "1,000" e o TTS
    # leria "um vírgula zero zero zero" em vez de "mil". Só casa com exatamente
    # três dígitos depois do ponto, então "3.14" fica para a troca de baixo.
    t = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", "", t)
    t = t.replace(".", ",")  # o resto do ponto: pausa, sem falar "ponto"
    t = re.sub(r"!{2,}", "!", t)  # "!!!" → "!"
    t = re.sub(r"\?{2,}", "?", t)  # "???" → "?"
    t = re.sub(r"[ \t]{2,}", " ", t)  # espaços duplicados
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)  # sem espaço antes da pontuação
    # Colapsa pontuação repetida que o saneamento acima pode criar: num texto
    # como "gritavam, ...brandindo", os "..." viram vírgula ao lado da vírgula
    # já existente e resultavam em ",,". Só repete caractere e nunca insere
    # espaço, então a vírgula decimal ("3,14") continua intacta.
    t = re.sub(r"([,;:])\1+", r"\1", t)
    # Rede de segurança final: só segue para o XTTS o que ele fala sem artefato
    # (letras, dígitos, sublinhado, espaço e a pontuação falável do bloco).
    # Qualquer outro glifo (emoji, símbolo, controle, aspas tipográficas) vira
    # espaço; o colapso abaixo fecha os buracos que isso pode abrir.
    t = re.sub(r"[^\w\s,.;:?!'\u2019-]", " ", t)
    t = re.sub(r"[ \t]{2,}", " ", t)  # espaços duplicados após a substituição
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)  # sem espaço antes da pontuação, de novo
    # Fim de texto não pede pausa pendurada. "?" e "!" ficam: são entonação,
    # não pontuação de prosódia pendente.
    return re.sub(r"[,\s]+$", "", t)


def _split_sentences(paragraph: str) -> list[str]:
    """Divide um parágrafo em frases (após . ! ? seguidos de espaço).

    O ponto só abre frase quando não faz parte de uma reticência: o segundo
    lookbehind recusa o corte se o ponto anterior também é pontuação, então
    "Olá... tudo bem?" vira uma frase só em vez de "Olá..." + "tudo bem?" (a
    pré-escuta mostraria um pedaço que a narração não falaria). O corte é por
    espaço, então a pontuação fica com a frase de origem.
    """
    parts = re.split(r"(?<=[.!?…])(?<![.!?…][.!?…])\s+", paragraph)
    return [p.strip() for p in parts if p.strip()]


def _pack_by_chars(sentences: list[str], budget: int) -> list[str]:
    """Agrupa frases consecutivas até estourar o orçamento de caracteres."""
    blocks: list[str] = []
    current: list[str] = []
    current_len = 0
    for sentence in sentences:
        extra = len(sentence) + (1 if current else 0)  # +1 pelo espaço de junção
        if current and current_len + extra > budget:
            blocks.append(" ".join(current))
            current, current_len = [sentence], len(sentence)
        else:
            current.append(sentence)
            current_len += extra
    if current:
        blocks.append(" ".join(current))
    return blocks


def split_blocks(
    script: str, *, target_seconds: int = 0, chars_per_second: float = CHARS_PER_SECOND
) -> list[str]:
    """Divide o roteiro em blocos e saneia a texto para o TTS.

    `target_seconds=0` (padrão) separa por parágrafo. Com `target_seconds>0`,
    separa em frases e as agrupa até atingir a duração alvo (usando a taxa
    medida `chars_per_second` como estimativa). Pontuação que o TTS vocaliza
    (reticências, pontos soltos) é saneada em qualquer modo.
    """
    normalized = script.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [c.strip() for c in re.split(r"\n\s*\n", normalized) if c.strip()]

    if target_seconds and target_seconds > 0:
        budget = max(1, int(target_seconds * chars_per_second))
        sentences: list[str] = []
        for paragraph in paragraphs:
            sentences.extend(_split_sentences(paragraph))
        raw_blocks = _pack_by_chars(sentences, budget)
    else:
        raw_blocks = paragraphs

    result: list[str] = []
    for block in raw_blocks:
        cleaned = sanitize_for_tts(block)
        if cleaned:
            result.append(cleaned)
    return result


def preview_script(script: str, *, max_chars: int = 160) -> str:
    """Extrai o trecho curto da pré-escuta de tom/velocidade.

    A síntese em CPU custa ~0,5 s por caractere, então narrar o roteiro inteiro
    só para ouvir o tom não é viável. Levamos a primeira frase, cortada em
    palavra inteira no limite de `max_chars` e saneada pelo mesmo caminho da
    narração real, então o que o usuário ouve é exatamente o que a narração
    produziria neste trecho (inclusive a pontuação saneada).
    """
    normalized = script.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return ""

    first_paragraph = re.split(r"\n\s*\n", normalized)[0].strip()
    # Divide no texto cru e saneia só a frase escolhida. Saneando o parágrafo
    # inteiro antes (como era), todo ponto viraria vírgula, a primeira frase
    # deixaria de existir e a pré-escuta engoliria até `max_chars` do parágrafo.
    # "Olá... tudo bem?" também não se parte: _split_sentences não abre frase
    # em ponto de reticência, então as duas enxergam a mesma frase.
    candidate = ""
    for frase in _split_sentences(first_paragraph):
        candidate = sanitize_for_tts(frase)
        if candidate:  # frase que só tem pontuação não serve de pré-escuta
            break
    if not candidate:
        candidate = sanitize_for_tts(first_paragraph)

    if len(candidate) > max(1, max_chars):
        cut = candidate[: max(1, max_chars)]
        # Corta em palavra inteira: um corte no meio deixa o resto "mudo" e soa
        # truncado, ruim justamente numa pré-escuta que serve para julgar.
        candidate = cut.rsplit(" ", 1)[0] if " " in cut else cut

    return candidate


def script_fingerprint(script: str, voice_name: str, *, split_target_seconds: int = 0) -> str:
    """Hash determinístico de (script, voz, corte) que invalida a fila se mudar."""
    payload = f"{voice_name}\n{split_target_seconds}\n{script}".encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class BlockResult:
    """Resultado de um bloco narrado (ou reaproveitado)."""

    index: int
    text: str
    duration_ms: int
    audio_path: Path


class NarrationQueue:
    """Fila de narração retomável sobre um diretório de saída.

    Não conhece exportação (wav/mp3 final, SRT, proveniência); isso fica em
    `export.py` (Task 8). Aqui o foco é: dividir, narrar, persistir, retomar.
    """

    def __init__(self, *, out_dir: Path, synthesizer: Synthesizer) -> None:
        self.out_dir = out_dir
        self.synthesizer = synthesizer

    # ------------------------------------------------------------ internos
    @property
    def _manifest_path(self) -> Path:
        return self.out_dir / _MANIFEST_NAME

    def _block_path(self, index: int) -> Path:
        return self.out_dir / f"block_{index:04d}.wav"

    def _load_manifest(self, fingerprint: str) -> dict | None:
        """Carrega o manifest se existir E o fingerprint casar. Senão None."""
        if not self._manifest_path.is_file():
            return None
        try:
            data = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        if data.get("fingerprint") != fingerprint:
            return None
        return data

    def _fresh_manifest(self, fingerprint: str, voice_name: str, total: int) -> dict:
        return {
            "fingerprint": fingerprint,
            "voice_name": voice_name,
            "total_blocks": total,
            "blocks": {},
        }

    def _write_manifest(self, manifest: dict) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _clear_stale_blocks(self) -> None:
        """Remove WAVs de blocos antigos (fila invalidada por fingerprint)."""
        if not self.out_dir.is_dir():
            return
        for stale in self.out_dir.glob("block_*.wav"):
            stale.unlink(missing_ok=True)

    def _block_is_done(self, manifest: dict, index: int) -> bool:
        entry = manifest["blocks"].get(str(index))
        if not entry:
            return False
        # Pronto só se o WAV correspondente ainda existir no disco.
        return self._block_path(index).is_file()

    # ------------------------------------------------------------ API
    def narrate(
        self,
        *,
        script: str,
        voice_name: str,
        reference_audios: tuple[Path, ...] = (),
        split_target_seconds: int = 0,
        control: NarrationControl | None = None,
    ) -> list[BlockResult]:
        """Narrar o roteiro em blocos, retomando o que já estava pronto.

        `split_target_seconds` controla o corte (0 = por parágrafo; 60/120 =
        ~1/2 minuto por bloco). `control`, se fornecido, é consultado antes de
        cada bloco e pode bloquear (pausa) ou levantar `NarrationCancelledError`.

        Valida o script na fronteira. Grava um WAV por bloco e o manifest a
        cada bloco concluído. Retorna os resultados em ordem de índice.
        """
        validate_script(script)
        blocks = split_blocks(script, target_seconds=split_target_seconds)
        fingerprint = script_fingerprint(
            script, voice_name, split_target_seconds=split_target_seconds
        )

        manifest = self._load_manifest(fingerprint)
        if manifest is None:
            # Fila nova ou invalidada (script/voz mudou): limpa resíduo antigo.
            self._clear_stale_blocks()
            manifest = self._fresh_manifest(fingerprint, voice_name, len(blocks))
        else:
            # Remove do manifest blocos cujo WAV sumiu do disco (retomar de verdade).
            manifest["blocks"] = {
                k: v for k, v in manifest["blocks"].items() if self._block_path(int(k)).is_file()
            }

        self.out_dir.mkdir(parents=True, exist_ok=True)
        results: list[BlockResult] = []

        for index, text in enumerate(blocks):
            block_path = self._block_path(index)
            if self._block_is_done(manifest, index):
                entry = manifest["blocks"][str(index)]
                results.append(
                    BlockResult(
                        index=index,
                        text=text,
                        duration_ms=int(entry["duration_ms"]),
                        audio_path=block_path,
                    )
                )
                continue

            # Gancho de pausa/cancelamento antes de narrar este bloco.
            if control is not None:
                control.before_block(index)

            audio = self.synthesizer.synthesize(
                text, voice_name=voice_name, reference_audios=reference_audios
            )
            audio.export(block_path, format="wav")
            duration_ms = len(audio)

            manifest["blocks"][str(index)] = {
                "text": text,
                "duration_ms": duration_ms,
            }
            # Crash safety: grava o manifest após cada bloco concluído.
            self._write_manifest(manifest)

            results.append(
                BlockResult(
                    index=index,
                    text=text,
                    duration_ms=duration_ms,
                    audio_path=block_path,
                )
            )

        return results

    def drop_block(self, index: int) -> None:
        """Invalida um bloco (apaga WAV + entrada do manifest) para re-narrá-lo.

        Usado pela interface para refazer só um bloco. A próxima chamada a
        `narrate` com o mesmo script/voz re-narrará apenas este bloco.
        """
        manifest = self._read_manifest_raw()
        if manifest is not None and str(index) in manifest.get("blocks", {}):
            del manifest["blocks"][str(index)]
            self._write_manifest(manifest)
        self._block_path(index).unlink(missing_ok=True)

    def _read_manifest_raw(self) -> dict | None:
        """Lê o manifest SEM checar fingerprint (para drop_block)."""
        if not self._manifest_path.is_file():
            return None
        try:
            data = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return data if isinstance(data, dict) else None

    def load_manifest_blocks(
        self, *, script: str, voice_name: str, split_target_seconds: int = 0
    ) -> list[dict]:
        """Retorna as entradas prontas do manifest (para re-montar fila/barra)."""
        fingerprint = script_fingerprint(
            script, voice_name, split_target_seconds=split_target_seconds
        )
        manifest = self._load_manifest(fingerprint)
        if manifest is None:
            return []
        return [
            {"index": int(k), **v}
            for k, v in sorted(manifest["blocks"].items(), key=lambda kv: int(kv[0]))
            if self._block_path(int(k)).is_file()
        ]
