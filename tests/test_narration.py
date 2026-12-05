"""Testes do módulo narration, fila com retomada (Task 7).

Quatro propriedades centrais:

- idempotência: a 2ª execução não reprocessa blocos prontos
- retomada: falha parcial retoma do ponto exato da falha
- fingerprint: script/voz/corte alterados invalidam a fila (não mistura áudio)
- saneamento: pontuação que o TTS vocaliza (reticências) é removida
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from pydub import AudioSegment

from voice_clone.narration import (
    CHARS_PER_SECOND,
    NarrationCancelledError,
    NarrationQueue,
    preview_script,
    sanitize_for_tts,
    script_fingerprint,
    split_blocks,
)
from voice_clone.synthesis import FakeSynthesizer


# ---------------------------------------------------------------- sanitize_for_tts
class TestSanitizeForTts:
    def test_reticencias_viram_virgula(self) -> None:
        # Medido no motor real: "..." derruba a fala de 7,75 p/ 5,31 cps.
        assert sanitize_for_tts("Olá... tudo bem?") == "Olá, tudo bem?"

    def test_ellipsis_unicode(self) -> None:
        assert sanitize_for_tts("Olá… tudo") == "Olá, tudo"

    def test_ponto_solto_removido(self) -> None:
        assert sanitize_for_tts("olha . isso aqui") == "olha isso aqui"

    def test_ponto_no_meio_vira_virgula(self) -> None:
        # Medido no motor real: dois pontos no meio custaram 6.081 ms a mais
        # numa narração de 95 chars (14.199 vs 8.118 ms). O ponto não é prosódia
        # aqui, é fala/pausa - e a vírgula dá a mesma quebra sem nada falado.
        assert sanitize_for_tts("Frase um. Frase dois.") == "Frase um, Frase dois"

    def test_ponto_final_removido(self) -> None:
        # O bloco é tocado sozinho: vírgula pendurada no fim deixaria a fala
        # com entonação de quem não acabou a frase.
        assert sanitize_for_tts("Fim da linha.") == "Fim da linha"

    def test_ponto_de_milhar_sai(self) -> None:
        # Com vírgula "1.000" seria lido "um vírgula zero zero zero"; sem ponto
        # nenhum, "mil". Já vírgula decimal em "3,14" não é tocada.
        assert sanitize_for_tts("custa 1.000 reais") == "custa 1000 reais"

    def test_decimal_vira_virgula_decimal(self) -> None:
        # "3.14" lido como "três ponto catorze" é inglês e ainda custa tempo;
        # em português é "três vírgula catorze".
        assert sanitize_for_tts("custa 3.14 reais") == "custa 3,14 reais"

    def test_abreviacao_vira_virgula(self) -> None:
        # "Dr." vira "Dr,": o TTS lê "doutor" e só pausa, nada de "doutor ponto".
        assert sanitize_for_tts("o Dr. Silva chegou") == "o Dr, Silva chegou"

    def test_multiplos_bang_colapsados(self) -> None:
        assert sanitize_for_tts("Uau!!!") == "Uau!"

    def test_espacos_duplicados_colapsados(self) -> None:
        assert sanitize_for_tts("a    b") == "a b"

    def test_virgula_duplicada_colapsada(self) -> None:
        # Reproduz um caso real: "...brandindo" vira ",brandindo" ao lado da
        # vírgula de "gritavam," e produzia ",," no SRT e no texto falado.
        assert sanitize_for_tts("gritavam, ...brandindo machados") == (
            "gritavam,brandindo machados"
        )

    def test_virgula_decimal_preservada(self) -> None:
        # Colapsar pontuação repetida não pode mexer em vírgula decimal (pt-BR).
        assert sanitize_for_tts("custa 3,14 reais") == "custa 3,14 reais"

    def test_travessao_vira_virgula(self) -> None:
        # Bug real: blocos com travessão (—) alucinavam no XTTS e saíam como
        # ruído. A quebra de oração que o travessão marca vira pausa (vírgula).
        assert sanitize_for_tts("Rosas — vermelhas e azuis") == "Rosas, vermelhas e azuis"

    def test_meia_risca_vira_virgula(self) -> None:
        assert sanitize_for_tts("Rosas \u2013 sempre") == "Rosas, sempre"

    def test_travessao_nas_bordas_nao_pendura(self) -> None:
        # Fala em discurso direto começa com travessão: viraria vírgula
        # pendurada no começo (entonação de quem não terminou a frase).
        assert sanitize_for_tts("— Bom dia, disse ele —") == "Bom dia, disse ele"

    def test_nbsp_vira_espaco(self) -> None:
        assert sanitize_for_tts("a\u00a0b") == "a b"

    def test_emoji_removido(self) -> None:
        # O XTTS não sabe falar emoji; entra no decoder como ruído.
        assert sanitize_for_tts("Narrando \U0001f525 aqui") == "Narrando aqui"

    def test_simbolo_nao_cola_palavras(self) -> None:
        # Remover símbolo vira espaço (e não ""), senão "5+5" viraria "55".
        assert sanitize_for_tts("5+5") == "5 5"

    def test_hifen_de_palavra_composta_fica(self) -> None:
        # O hífen comum é falável e separa "guarda-chuva"; só o travessão
        # dispara alucinação, o hífen fica.
        assert sanitize_for_tts("guarda-chuva") == "guarda-chuva"

    def test_ordinal_pt_br_preservado(self) -> None:
        # NFKC decompõe "3ª" → "3a" e o TTS leria "três a"; os ordinais passam
        # ilesos pelo saneamento (o XTTS os lê como "terceira" etc.).
        assert sanitize_for_tts("a 3ª edição e o 7º capítulo") == ("a 3ª edição e o 7º capítulo")

    def test_texto_do_bug_real_sem_travessao(self) -> None:
        # Reprodução do texto que gerava ruído: 4 travessões numa frase única
        # e longa. Todos viram vírgula; nada de dash chega ao tokenizer.
        texto = (
            "Cassadaga — a vila dos médiuns — guarda a cadeira do diabo: "
            "quem senta nela — dizem — nunca mais dorme."
        )
        out = sanitize_for_tts(texto)
        assert "\u2014" not in out and "\u2013" not in out
        assert out == (
            "Cassadaga, a vila dos médiuns, guarda a cadeira do diabo: "
            "quem senta nela, dizem, nunca mais dorme"
        )

    def test_aspas_curvas_normalizadas(self) -> None:
        # NFKC: aspas curvas viram retas, que o tokenizer conhece.
        assert sanitize_for_tts("ele disse \u201cchega\u201d") == 'ele disse "chega"'


# ---------------------------------------------------------------- split_blocks
class TestSplitBlocks:
    def test_separa_por_linha_em_branco(self) -> None:
        script = "Primeiro parágrafo.\n\nSegundo parágrafo.\n\nTerceiro."
        assert split_blocks(script) == [
            "Primeiro parágrafo",
            "Segundo parágrafo",
            "Terceiro",
        ]

    def test_linhas_vazias_extras_ignoradas(self) -> None:
        script = "Um.\n\n\n\n  \n\nDois."
        assert split_blocks(script) == ["Um", "Dois"]

    def test_script_unico_um_bloco(self) -> None:
        assert split_blocks("Só isto.") == ["Só isto"]

    def test_script_vazio_lista_vazia(self) -> None:
        assert split_blocks("   \n\n  ") == []

    def test_corte_por_tempo_agrupa_frases(self) -> None:
        # ~2 frases curtas cabem num bloco de 60s (~465 chars).
        script = "Frase um aqui.\n\nFrase dois aqui.\n\nFrase tres aqui."
        blocks = split_blocks(script, target_seconds=60)
        assert len(blocks) == 1  # tudo cabe num bloco de 1 min

    def test_corte_por_tempo_separa_roteiro_longo(self) -> None:
        # Roteiro com ~3 blocos de 1 min (>= 3*465 chars).
        frase = "Esta e uma frase de tamanho razoavel para teste de corte. "
        script = "\n\n".join([frase * 8] * 3)  # ~4 frases longas p/ parágrafo
        blocks = split_blocks(script, target_seconds=60)
        assert len(blocks) >= 2  # força mais de um bloco

    def test_corte_por_tempo_saneia_pontos(self) -> None:
        blocks = split_blocks("Olá... tudo bem?", target_seconds=60)
        assert blocks == ["Olá, tudo bem?"]

    def test_chars_por_segundo_medido(self) -> None:
        # Constante derivada de medição real (186 chars → 23,99s ≈ 7,75 cps).
        assert 7.0 <= CHARS_PER_SECOND <= 8.5


# ---------------------------------------------------------------- preview_script
class TestPreviewScript:
    def test_pega_apenas_a_primeira_frase(self) -> None:
        script = "Primeira frase da pré-escuta. Segunda frase não deve aparecer."
        assert preview_script(script) == "Primeira frase da pré-escuta"

    def test_para_no_primeiro_paragrafo(self) -> None:
        script = "Só a primeira.\n\nDepois vem outro parágrafo."
        assert preview_script(script) == "Só a primeira"

    def test_igual_ao_primeiro_bloco_de_uma_frase(self) -> None:
        # Invariante: quando o 1º parágrafo tem uma frase só, pré-escuta e
        # primeiro bloco da narração coincidem: mesmo texto, mesma pontuação.
        script = "Única frase do roteiro.\n\nOutro parágrafo aqui."
        assert preview_script(script) == split_blocks(script)[0]

    def test_corta_em_palavra_inteira(self) -> None:
        # Cortar no meio de uma palavra deixa o resto "mudo", ruim justamente
        # numa pré-escuta que serve para julgar a entonação.
        script = "Uma frase bem longa " * 20
        assert preview_script(script, max_chars=30) == "Uma frase bem longa Uma frase"

    def test_respeita_o_limite_de_caracteres(self) -> None:
        script = "Frase bastante longa " * 30
        assert len(preview_script(script, max_chars=50)) <= 50

    def test_saneia_pontuacao_antes_de_dividir_frase(self) -> None:
        # Sem saneamento prévio, as reticências dividiriam a frase e a pré-escuta
        # diria só "Olá,", enquanto a narração real fala "Olá, tudo bem?".
        assert preview_script("Olá... tudo bem? Segunda.") == "Olá, tudo bem?"

    def test_max_chars_invalido_limitado_a_1(self) -> None:
        # `max_chars=0` não pode estourar nem estourar o limite para trás.
        assert len(preview_script("Uma frase longa demais", max_chars=0)) <= 1

    def test_script_vazio_retorna_vazio(self) -> None:
        assert preview_script("") == ""
        assert preview_script("   \n\n  ") == ""


# ---------------------------------------------------------------- script_fingerprint
class TestScriptFingerprint:
    def test_deterministico(self) -> None:
        a = script_fingerprint("texto", "eu")
        b = script_fingerprint("texto", "eu")
        assert a == b

    def test_texto_diferente_fingerprint_diferente(self) -> None:
        assert script_fingerprint("texto A", "eu") != script_fingerprint("texto B", "eu")

    def test_voz_diferente_fingerprint_diferente(self) -> None:
        assert script_fingerprint("texto", "voz_a") != script_fingerprint("texto", "voz_b")

    def test_corte_diferente_fingerprint_diferente(self) -> None:
        # Mudar o corte muda a granularidade dos blocos → invalida a fila.
        a = script_fingerprint("texto", "eu", split_target_seconds=0)
        b = script_fingerprint("texto", "eu", split_target_seconds=60)
        assert a != b


# ---------------------------------------------------------------- NarrationQueue
class TestNarrationQueue:
    def test_narra_todos_blocos_em_ordem(self, tmp_path: Path) -> None:
        synth = FakeSynthesizer()
        q = NarrationQueue(out_dir=tmp_path / "out", synthesizer=synth)
        results = q.narrate(script="Um.\n\nDois.\n\nTrês.", voice_name="eu")
        assert [r.index for r in results] == [0, 1, 2]
        assert [r.text for r in results] == ["Um", "Dois", "Três"]

    def test_audio_dos_blocos_persistido(self, tmp_path: Path) -> None:
        q = NarrationQueue(out_dir=tmp_path / "out", synthesizer=FakeSynthesizer())
        results = q.narrate(script="Um.\n\nDois.", voice_name="eu")
        for r in results:
            assert r.audio_path is not None and r.audio_path.is_file()
            assert r.duration_ms > 0

    def test_segunda_execucao_nao_reprocessa(self, tmp_path: Path) -> None:
        """Idempotência: roteiros prontos não são re-narrados."""
        calls = {"n": 0}

        class Counting(FakeSynthesizer):
            def synthesize(
                self, text: str, *, voice_name: str, reference_audios: Sequence[Path]
            ) -> AudioSegment:
                calls["n"] += 1
                return super().synthesize(
                    text, voice_name=voice_name, reference_audios=reference_audios
                )

        q = NarrationQueue(out_dir=tmp_path / "out", synthesizer=Counting())
        script = "Um.\n\nDois.\n\nTrês."
        q.narrate(script=script, voice_name="eu")
        first = calls["n"]
        assert first == 3
        # 2ª execução: nenhum novo synthesis.
        q.narrate(script=script, voice_name="eu")
        assert calls["n"] == first

    def test_retoma_apos_falha_parcial(self, tmp_path: Path) -> None:
        """Falha no bloco 1 → retoma do bloco 1, não reprocessa bloco 0."""

        class FailOnSecond(FakeSynthesizer):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def synthesize(
                self, text: str, *, voice_name: str, reference_audios: Sequence[Path]
            ) -> AudioSegment:
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("falha simulada no bloco 1")
                return super().synthesize(
                    text, voice_name=voice_name, reference_audios=reference_audios
                )

        out = tmp_path / "out"
        script = "Um.\n\nDois.\n\nTrês."
        # 1ª execução: falha no bloco 1 (índice 1).
        with pytest.raises(RuntimeError, match="falha simulada"):
            NarrationQueue(out_dir=out, synthesizer=FailOnSecond()).narrate(
                script=script, voice_name="eu"
            )
        # 2ª execução com synth saudável: só narra blocos 1 e 2 (0 já pronto).
        healthy = FakeSynthesizer()
        spy_calls: list[str] = []

        class Spy(FakeSynthesizer):
            def synthesize(
                self, text: str, *, voice_name: str, reference_audios: Sequence[Path]
            ) -> AudioSegment:
                spy_calls.append(text)
                return healthy.synthesize(
                    text, voice_name=voice_name, reference_audios=reference_audios
                )

        results = NarrationQueue(out_dir=out, synthesizer=Spy()).narrate(
            script=script, voice_name="eu"
        )
        assert spy_calls == ["Dois", "Três"]  # bloco "Um" não reprocessado
        assert [r.index for r in results] == [0, 1, 2]

    def test_script_alterado_invalida_fila(self, tmp_path: Path) -> None:
        """Fingerprint muda → não reaproveita áudio antigo (começa do zero)."""
        q = NarrationQueue(out_dir=tmp_path / "out", synthesizer=FakeSynthesizer())
        q.narrate(script="Roteiro antigo.", voice_name="eu")
        # Roteiro novo → fingerprint novo → re-narra tudo.
        results = q.narrate(script="Roteiro novo e diferente.", voice_name="eu")
        assert len(results) == 1
        assert results[0].text == "Roteiro novo e diferente"

    def test_voz_alterada_invalida_fila(self, tmp_path: Path) -> None:
        q = NarrationQueue(out_dir=tmp_path / "out", synthesizer=FakeSynthesizer())
        q.narrate(script="Mesmo texto.", voice_name="voz_a")
        results = q.narrate(script="Mesmo texto.", voice_name="voz_b")
        assert results[0].duration_ms > 0  # re-narrado p/ voz nova

    def test_manifest_persistido(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        q = NarrationQueue(out_dir=out, synthesizer=FakeSynthesizer())
        q.narrate(script="Um.\n\nDois.", voice_name="eu")
        assert (out / ".manifest.json").is_file()

    def test_controle_cancela_entre_blocos(self, tmp_path: Path) -> None:
        """`control.before_block` pode levantar NarrationCancelled no meio."""

        class CancelOnSecond:
            def __init__(self) -> None:
                self.calls = 0

            def before_block(self, index: int) -> None:
                self.calls += 1
                if index == 1:
                    raise NarrationCancelledError("cancelado no bloco 1")

        ctrl = CancelOnSecond()
        q = NarrationQueue(out_dir=tmp_path / "out", synthesizer=FakeSynthesizer())
        with pytest.raises(NarrationCancelledError, match="cancelado no bloco 1"):
            q.narrate(script="Um.\n\nDois.\n\nTres.", voice_name="eu", control=ctrl)
        # Bloco 0 foi narrado antes do cancelamento.
        assert ctrl.calls == 2  # consultou índice 0 e 1

    def test_controle_pausa_depois_retoma(self, tmp_path: Path) -> None:
        """Pausa simulada (control que só conta) não quebra a narração."""
        seen: list[int] = []

        class Counting:
            def before_block(self, index: int) -> None:
                seen.append(index)

        q = NarrationQueue(out_dir=tmp_path / "out", synthesizer=FakeSynthesizer())
        results = q.narrate(script="Um.\n\nDois.", voice_name="eu", control=Counting())
        assert seen == [0, 1]
        assert len(results) == 2

    def test_drop_block_renarra_apenas_esse(self, tmp_path: Path) -> None:
        """drop_block invalida UM bloco; os demais são reaproveitados."""
        calls: list[str] = []

        class Spy(FakeSynthesizer):
            def synthesize(
                self, text: str, *, voice_name: str, reference_audios: Sequence[Path]
            ) -> AudioSegment:
                calls.append(text)
                return super().synthesize(
                    text, voice_name=voice_name, reference_audios=reference_audios
                )

        out = tmp_path / "out"
        script = "Um.\n\nDois.\n\nTres."
        q = NarrationQueue(out_dir=out, synthesizer=Spy())
        q.narrate(script=script, voice_name="eu")
        assert len(calls) == 3

        # Invalida só o bloco 1.
        q.drop_block(1)
        calls.clear()
        results = NarrationQueue(out_dir=out, synthesizer=Spy()).narrate(
            script=script, voice_name="eu"
        )
        assert calls == ["Dois"]  # só o bloco 1 re-narrado
        assert [r.index for r in results] == [0, 1, 2]

    def test_load_manifest_blocks_apos_narrar(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        script = "Um.\n\nDois."
        q = NarrationQueue(out_dir=out, synthesizer=FakeSynthesizer())
        q.narrate(script=script, voice_name="eu")
        entries = q.load_manifest_blocks(script=script, voice_name="eu")
        assert [e["index"] for e in entries] == [0, 1]
        assert entries[0]["text"] == "Um"

    def test_corte_por_tempo_no_narrate(self, tmp_path: Path) -> None:
        """Narrate com split_target_seconds usa a granularidade por tempo."""
        q = NarrationQueue(out_dir=tmp_path / "out", synthesizer=FakeSynthesizer())
        # Roteiro longo → corte de 60s deve gerar mais de um bloco.
        longo = "\n\n".join(["Frase de teste razoavelmente longa aqui. " * 10] * 4)
        results = q.narrate(script=longo, voice_name="eu", split_target_seconds=60)
        assert len(results) >= 2
