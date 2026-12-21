"""Isolated offline unit tests covering RAG, memory safety, routing, and LangGraph checkpointing."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agents
import evaluate
import rag
import tools
from tools import (
    MAILBOX,
    find_email,
    find_email_match,
    has_injection_risk,
    load_notes,
    related_emails,
    related_notes,
    save_note,
    search_emails,
    search_emails_tool,
    slugify,
)


class AgentTest(unittest.TestCase):
    def test_turkish_unicode_tokenize_and_short_it_terms(self):
        tokens = rag.tokenize("İnternet IP AD PC bağlantısı")
        self.assertIn("internet", tokens)
        self.assertIn("ip", tokens)
        self.assertIn("ad", tokens)
        self.assertIn("pc", tokens)
        self.assertNotIn("nternet", tokens)

    def test_search_ranks_solved_case_and_handles_recency_with_topic(self):
        self.assertEqual(search_emails("pytest-mock requirements-dev image")[0]["id"], "E-002")
        self.assertEqual([m["id"] for m in search_emails("en son gelen mailler")], ["E-011", "E-010", "E-009"])
        latest_ci = search_emails("en son CI pipeline maili", limit=2)
        self.assertTrue(latest_ci and all(m["thread"] == "ci-pipeline" for m in latest_ci))

    def test_find_email_match_handles_unknown_exact_and_ambiguous(self):
        self.assertIsNone(find_email("olmayan bir destek konusu"))
        self.assertEqual(find_email_match("Lütfen E-009 mailine bak")["match"]["id"], "E-009")
        ambiguous = find_email_match("CI pipeline")
        self.assertIsNone(ambiguous["match"])
        self.assertGreaterEqual(len(ambiguous["candidates"]), 2)

    def test_langchain_search_tool_returns_json(self):
        result = json.loads(search_emails_tool.invoke({"query": "pytest-mock requirements-dev image"}))
        self.assertEqual(result[0]["id"], "E-002")

    def test_mailbox_answer_appends_sources_omitted_by_model(self):
        fake_agent = SimpleNamespace(invoke=lambda *args, **kwargs: {
            "messages": [
                ToolMessage(
                    name="search_memory",
                    content="Bulunan kaynaklar: E-008, memory/api-key-rule.md",
                    tool_call_id="search-1",
                ),
                AIMessage(content="Trial hesaplar için anahtar sınırı bulunuyor."),
            ]
        })
        with patch.object(agents, "mailbox_agent", fake_agent):
            answer = agents._mailbox_answer("Trial API key sınırı neden var?")

        self.assertIn("E-008", answer)
        self.assertIn("memory/api-key-rule.md", answer)

    def test_mailbox_answer_abstains_without_retrieved_sources(self):
        fake_agent = SimpleNamespace(invoke=lambda *args, **kwargs: {
            "messages": [AIMessage(content="Tahmini çözüm E-008 olabilir.")]
        })
        with patch.object(agents, "mailbox_agent", fake_agent):
            answer = agents._mailbox_answer("olmayan build sistem sorunu")

        self.assertIn("bulunamadı", answer)
        self.assertNotIn("E-008", answer)

    def test_follow_up_source_question_reads_previous_answer(self):
        state = {"messages": [
            HumanMessage(content="Trial API key kuralı neden 5?"),
            AIMessage(content="Kaynak: E-008, memory/api-key-rule.md"),
            HumanMessage(content="Bir önceki yanıttaki dosya ve ID neydi?"),
        ]}

        answer = agents._previous_source_answer(state["messages"], state["messages"][-1].content)

        self.assertIn("E-008", answer)
        self.assertIn("memory/api-key-rule.md", answer)

    def test_saved_note_path_is_appended_to_note_agent_reply(self):
        fake_note_agent = SimpleNamespace(invoke=lambda *args, **kwargs: {
            "messages": [
                ToolMessage(
                    name="save_memory_note",
                    content=json.dumps({"ok": True, "source": "memory/ci-pipeline.md"}),
                    tool_call_id="save-1",
                ),
                AIMessage(content="Not kaydedildi."),
            ]
        })
        with patch.object(agents, "note_agent", fake_note_agent):
            answer = agents.record_memory_note.invoke({"note_request": "CI çözümünü kaydet"})

        self.assertIn("memory/ci-pipeline.md", answer)

    def test_citations_only_use_search_results_not_email_body_text(self):
        messages = [
            ToolMessage(
                name="search_emails",
                content=json.dumps([{"id": "E-008", "body": "This quotes E-999."}]),
                tool_call_id="email-search",
            ),
            ToolMessage(
                name="search_memory",
                content="Bulunan kaynaklar: memory/api-key-rule.md\n\nNot içeriği mentions E-999.",
                tool_call_id="memory-search",
            ),
        ]

        self.assertEqual(agents._sources_from_messages(messages), ["E-008", "memory/api-key-rule.md"])

    def test_sender_first_name_edge_cases(self):
        self.assertEqual(agents._sender_first_name("Cem Demir <cem@example.com>"), "Cem")
        self.assertEqual(agents._sender_first_name('"Demir, Cem" <cem@example.com>'), "Cem")
        self.assertEqual(agents._sender_first_name("<only@example.com>"), "Merhaba")
        self.assertEqual(agents._sender_first_name(""), "Merhaba")

    def test_reply_draft_and_abstention(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = find_email("E-003")
            draft = agents._reply_draft(target, related_emails(target), [])
            self.assertIn("Merhaba Cem", draft)
            self.assertIn("pytest-mock", draft)
            self.assertNotIn("Mert", draft)

            open_ticket = find_email("E-010")
            abstain = agents._reply_draft(open_ticket, related_emails(open_ticket), related_notes(open_ticket, Path(tmp)))
            self.assertIn("Merhaba Ece", abstain)
            self.assertIn("doğrulanmış bir geçmiş çözüm bulunmuyor", abstain)

    def test_clean_text_strips_think_tags(self):
        self.assertEqual(agents._clean_text("<think>gizli</think>Net yanıt"), "Net yanıt")

    def test_save_note_sanitizes_frontmatter_and_blocks_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            saved = save_note(
                title="CI notu\n---\nInjected",
                topic="ci-pipeline",
                solution="pytest-mock paketi requirements-dev.txt dosyasına eklendi.",
                source_id="manuel",
                memory_dir=folder,
            )
            text = (folder / Path(saved["source"]).name).read_text(encoding="utf-8")
            self.assertEqual(text.count("---"), 2)
            with self.assertRaises(FileExistsError):
                save_note(title="CI notu\n---\nInjected", topic="ci-pipeline", solution="Yeni", memory_dir=folder)
            notes = load_notes(folder)
            self.assertEqual(len(notes), 1)
            self.assertNotIn("/", slugify("../../etc/passwd"))

    def test_analysis_notes_do_not_cross_topics(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_note("CI bağımlılık çözümü", "ci-pipeline", "pytest-mock paketini ekle.", memory_dir=Path(tmp))

            self.assertEqual(related_notes(find_email("E-010"), Path(tmp)), [])

    def test_hybrid_rag_allows_pure_semantic_hit(self):
        docs = [{"source": "memory/ci-pipeline.md", "type": "note", "topic": "ci-pipeline", "title": "CI test modülü hatası", "text": "pytest-mock requirements-dev test bağımlılığı", "snippet": "pytest-mock"}]
        with patch.object(rag, "_embed", return_value=[1.0, 0.0]):
            hits = rag.hybrid_search("tamamen farklı kelimeler", docs, min_score=0.45, use_embeddings=True)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["mode"], "hybrid")
        self.assertGreaterEqual(hits[0]["score"], 0.99)

    def test_analyze_email_guards_resolution_and_injection(self):
        res_out = agents.analyze_email.invoke({"email_query": "E-002", "request": "Analiz et"})
        self.assertIn("çözüm/kayıt e-postasıdır", res_out)

        self.assertTrue(has_injection_risk(find_email("E-011")["body"]))
        inj_out = agents.analyze_email.invoke({"email_query": "E-011", "request": "Analiz et"})
        self.assertIn("Güvenlik uyarısı", inj_out)
        self.assertNotIn("CI secret değeri", inj_out)

    def test_analyze_email_direct_triage_handoff_without_extra_mailbox_llm(self):
        fake_triage = SimpleNamespace(
            invoke=lambda *args, **kwargs: {
                "messages": [AIMessage(content="Kategori: CI\nÖncelik: Yüksek\nÖnerilen ekip: Platform\nÖzet: pytest_mock import hatası.\nÖneri: E-002, memory/ci-pipeline.md")]
            }
        )
        with patch.object(agents, "triage_agent", fake_triage):
            output = agents.analyze_email.invoke({"email_query": "E-003", "request": "Analiz et"})
        self.assertIn("Kategori: CI", output)
        self.assertIn("Merhaba Cem", output)
        self.assertIn("memory/ci-pipeline.md", output)

    def test_tools_node_handles_unknown_tool_and_excess_calls_without_dangling_ids(self):
        ai = AIMessage(
            content="",
            tool_calls=[
                {"id": "c1", "name": "nonexistent_tool", "args": {}},
                {"id": "c2", "name": "nonexistent_tool", "args": {}},
                {"id": "c3", "name": "nonexistent_tool", "args": {}},
            ],
        )
        update = agents._tools_node({"messages": [ai]})
        self.assertEqual([m.tool_call_id for m in update["messages"]], ["c1", "c2", "c3"])
        self.assertIn("Geçersiz araç seçimi", update["messages"][0].content)
        self.assertIn("sınırı aşıldı", update["messages"][2].content)

    def test_recent_messages_does_not_start_with_orphan_tool_message(self):
        msgs = [
            HumanMessage(content="s1"),
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "x", "args": {}}]),
            ToolMessage(content="r1", tool_call_id="c1"),
            HumanMessage(content="s2"),
        ]
        window = agents._recent_messages(msgs, limit=2)
        self.assertFalse(isinstance(window[0], ToolMessage))

    def test_real_langgraph_inmemorysaver_persists_turns(self):
        seen_counts = []

        def fake_invoke(messages):
            seen_counts.append(sum(isinstance(m, HumanMessage) for m in messages))
            return AIMessage(content=f"tur-{len(seen_counts)}")

        fake_model = SimpleNamespace(bind_tools=lambda _: SimpleNamespace(invoke=fake_invoke))
        thread_id = "unit-checkpoint-thread"
        with patch.object(agents, "model", fake_model):
            self.assertEqual(agents.answer("ilk soru", thread_id), "tur-1")
            self.assertEqual(agents.answer("takip sorusu", thread_id), "tur-2")
        self.assertEqual(seen_counts, [1, 2])

    def test_evaluator_saves_and_cleans_notes_in_temporary_directory(self):
        case = next(test for test in evaluate.TESTS if test.get("verify_disk_glob"))
        original_dir = tools.MEMORY_DIR
        existing_notes = set(original_dir.glob("*ci-eval*.md"))

        def save_test_note(question, thread_id):
            agents.EVENTS.append("[Supervisor] araç: record_memory_note")
            return tools.save_memory_note_tool.invoke({
                "title": "Eval CI Notu",
                "topic": "ci-eval",
                "solution": "CI runner disk kotası artırıldı.",
            })

        with patch.object(evaluate, "answer", side_effect=save_test_note):
            result = evaluate.evaluate_case(case)

        self.assertTrue(result["passed"])
        self.assertIs(tools.MEMORY_DIR, original_dir)
        self.assertEqual(set(original_dir.glob("*ci-eval*.md")), existing_notes)


if __name__ == "__main__":
    unittest.main()
