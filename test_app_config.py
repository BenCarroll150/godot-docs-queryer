import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from app_config import load_app_settings
from conversation import ConversationConfig, ConversationManager, RAGContext
from embeddings_generator import EmbeddingsGenerator
from retrieval_system import RetrievalSystem
import setup_code_rag


class AppConfigTests(unittest.TestCase):
    def test_loads_user_facing_defaults_and_documentation_prompt_url(self):
        settings = load_app_settings()

        self.assertEqual(settings.godot_docs.version, "4.4")
        self.assertEqual(settings.chat.api_url, "http://localhost:8000/v1/chat/completions")
        self.assertEqual(settings.chat.tokenizer, settings.chat.model)
        self.assertEqual(settings.embeddings.model, "intfloat/e5-base-v2")
        self.assertEqual(settings.retrieval.max_results, 5)
        self.assertIn(
            settings.godot_docs.base_url,
            settings.chat.system_prompt_for(settings.godot_docs.base_url),
        )

    def test_accepts_integer_values_for_float_settings(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_file = Path(temporary_directory) / "settings.toml"
            config_file.write_text(
                "[chat]\ntemperature = 1\nrequest_timeout_seconds = 60\n"
                "[retrieval]\nsimilarity_threshold = 1\n",
                encoding="utf-8",
            )

            settings = load_app_settings(config_file)

            self.assertEqual(settings.chat.temperature, 1.0)
            self.assertEqual(settings.chat.request_timeout_seconds, 60.0)
            self.assertEqual(settings.retrieval.similarity_threshold, 1.0)

    def test_rejects_invalid_documentation_version(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_file = Path(temporary_directory) / "settings.toml"
            config_file.write_text('[godot_docs]\nversion = "../latest"\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "release number"):
                load_app_settings(config_file)

    @patch("conversation.requests.post")
    @patch("conversation.AutoTokenizer.from_pretrained")
    def test_chat_uses_configured_server_and_timeout(self, tokenizer_factory, post):
        settings = load_app_settings()
        tokenizer = Mock()
        tokenizer.encode.return_value = [1]
        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": "Answer"}}],
            "usage": {"completion_tokens": 1},
        }
        post.return_value = response
        tokenizer_factory.return_value = tokenizer

        manager = ConversationManager()
        manager.chat("Question")

        tokenizer_factory.assert_called_once_with(settings.chat.tokenizer, use_fast=True)
        self.assertEqual(post.call_args.args[0], settings.chat.api_url)
        self.assertEqual(post.call_args.kwargs["timeout"], settings.chat.request_timeout_seconds)
        self.assertEqual(post.call_args.kwargs["json"]["model"], settings.chat.model)

    @patch("conversation.requests.post")
    @patch("conversation.AutoTokenizer.from_pretrained")
    def test_api_key_is_read_from_environment_not_config(self, tokenizer_factory, post):
        tokenizer = Mock()
        tokenizer.encode.return_value = [1]
        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": "Answer"}}],
            "usage": {"completion_tokens": 1},
        }
        post.return_value = response
        tokenizer_factory.return_value = tokenizer
        config = ConversationConfig(
            name="test",
            system_prompt="test",
            api_key_env="GODOT_TEST_API_KEY",
        )

        with patch.dict(os.environ, {"GODOT_TEST_API_KEY": "not-a-real-key"}):
            ConversationManager(config=config).chat("Question")

        self.assertEqual(
            post.call_args.kwargs["headers"]["Authorization"],
            "Bearer not-a-real-key",
        )

    @patch("embeddings_generator.AutoModel.from_pretrained")
    @patch("embeddings_generator.AutoTokenizer.from_pretrained")
    def test_embedding_generator_defaults_to_configured_model_and_chunking(
        self,
        tokenizer_factory,
        model_factory,
    ):
        settings = load_app_settings()
        model = Mock()
        model.to.return_value = model
        model_factory.return_value = model

        with tempfile.TemporaryDirectory() as temporary_directory:
            generator = EmbeddingsGenerator(output_dir=temporary_directory)

        tokenizer_factory.assert_called_once_with(settings.embeddings.model)
        model_factory.assert_called_once_with(settings.embeddings.model)
        self.assertEqual(generator.max_chunk_length, settings.embeddings.max_chunk_length)
        self.assertEqual(generator.overlap_tokens, settings.embeddings.overlap_tokens)

    def test_embedding_chunker_splits_long_words_at_token_boundaries(self):
        class CharacterTokenizer:
            def __call__(self, text, add_special_tokens=True):
                if text == "passage: ":
                    input_ids = [1]
                elif text.startswith("passage: "):
                    input_ids = [1] + [ord(character) + 10 for character in text[9:]]
                else:
                    input_ids = [ord(character) + 10 for character in text]
                if add_special_tokens:
                    input_ids = self.build_inputs_with_special_tokens(input_ids)
                return {"input_ids": input_ids}

            def num_special_tokens_to_add(self, pair=False):
                return 2

            def build_inputs_with_special_tokens(self, token_ids):
                return [101, *token_ids, 102]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(chr(token_id - 10) for token_id in token_ids)

        generator = EmbeddingsGenerator.__new__(EmbeddingsGenerator)
        generator.target_chunk_length = 8
        generator.overlap_tokens = 2
        generator.tokenizer = CharacterTokenizer()
        content = "abcdefghijklmn"

        prepared_chunks = generator.prepare_text_for_embedding(
            {"heading": "", "content": content}
        )

        self.assertEqual(
            [text for text, _ in prepared_chunks],
            [
                "passage: abcde",
                "passage: defgh",
                "passage: ghijk",
                "passage: jklmn",
            ],
        )
        self.assertTrue(
            all(len(input_ids) <= generator.target_chunk_length for _, input_ids in prepared_chunks)
        )
        self.assertEqual(
            prepared_chunks[0][1][-3:-1],
            prepared_chunks[1][1][2:4],
        )

    def test_retrieval_rejects_an_index_built_with_a_different_embedding_model(self):
        settings = load_app_settings()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            embeddings_file = root / "chunk_embeddings.npz"
            np.savez(
                embeddings_file,
                embeddings=np.array([[1.0, 0.0]]),
                metadata=np.array(
                    {
                        "model_name": "different/model",
                        "max_chunk_length": settings.embeddings.max_chunk_length,
                        "overlap_tokens": settings.embeddings.overlap_tokens,
                    },
                    dtype=object,
                ),
            )

            retriever = RetrievalSystem.__new__(RetrievalSystem)
            retriever.model_name = settings.embeddings.model
            retriever.embeddings_file = embeddings_file
            retriever.metadata_file = root / "chunk_metadata.json"

            with self.assertRaisesRegex(ValueError, "does not match"):
                retriever.load_data()

    def test_retrieval_rejects_embeddings_with_inconsistent_metadata_count(self):
        settings = load_app_settings()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            embeddings_file = root / "chunk_embeddings.npz"
            np.savez(
                embeddings_file,
                embeddings=np.array([[1.0, 0.0], [0.0, 1.0]]),
                metadata=np.array(
                    {
                        "model_name": settings.embeddings.model,
                        "max_chunk_length": settings.embeddings.max_chunk_length,
                        "overlap_tokens": settings.embeddings.overlap_tokens,
                    },
                    dtype=object,
                ),
            )
            metadata_file = root / "chunk_metadata.json"
            metadata_file.write_text(json.dumps([{"content": "one"}]), encoding="utf-8")

            retriever = RetrievalSystem.__new__(RetrievalSystem)
            retriever.model_name = settings.embeddings.model
            retriever.embeddings_file = embeddings_file
            retriever.metadata_file = metadata_file

            with self.assertRaisesRegex(ValueError, "inconsistent entry counts"):
                retriever.load_data()

    @patch("conversation.AutoTokenizer.from_pretrained")
    def test_conversation_history_is_trimmed_to_context_limit(self, tokenizer_factory):
        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda text: list(text)
        tokenizer_factory.return_value = tokenizer
        config = ConversationConfig(
            name="test",
            system_prompt="system",
            max_history=100,
            max_context_length=20,
            max_new_tokens=5,
        )

        manager = ConversationManager(config=config)
        manager.add_user_message("one")
        manager.add_assistant_message("two")
        manager.add_user_message("three")

        self.assertEqual(manager.messages[0].role, "system")
        self.assertLessEqual(manager.total_tokens, 15)

    @patch("conversation.requests.post")
    @patch("conversation.AutoTokenizer.from_pretrained")
    def test_rag_context_is_cleared_after_api_error(
        self,
        tokenizer_factory,
        post,
    ):
        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda text: list(text)
        tokenizer_factory.return_value = tokenizer
        post.side_effect = RuntimeError("server unavailable")
        manager = ConversationManager()
        manager.inject_rag_context(
            [RAGContext(content="context", source="docs/test.html", score=0.9)]
        )

        with self.assertRaisesRegex(RuntimeError, "server unavailable"):
            manager.chat("Question")

        self.assertIsNone(manager.config.rag_contexts)
        self.assertNotIn("Context Information:", manager.messages[0].content)

    def test_code_only_setup_preserves_docs_and_skips_docs_checks(self):
        settings = load_app_settings()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            processed_dir = root / "processed"
            processed_dir.mkdir()
            project_dir = root / "project"
            (project_dir / "scripts").mkdir(parents=True)
            (project_dir / "project.godot").write_text("", encoding="utf-8")
            (project_dir / "scripts" / "player.gd").write_text("extends Node", encoding="utf-8")

            old_documentation_chunk = {
                "type": "documentation",
                "source": "godot-docs/classes/node.html",
                "content": "Existing documentation",
            }
            old_project_chunk = {
                "type": "code_gdscript",
                "source": str(project_dir / "scripts" / "player.gd"),
                "content": "Old project code",
            }
            other_project_chunk = {
                "type": "code_gdscript",
                "source": str(root / "other-project" / "main.gd"),
                "content": "Other project code",
            }
            processed_chunks = processed_dir / "processed_chunks.json"
            processed_chunks.write_text(
                json.dumps(
                    [old_documentation_chunk, old_project_chunk, other_project_chunk]
                ),
                encoding="utf-8",
            )
            previous_documentation_config = {
                "version": "older",
                "language": "en",
                "local_dir": "old-docs",
            }
            (processed_dir / "index_config.json").write_text(
                json.dumps(
                    {
                        "documentation": previous_documentation_config,
                        "embeddings": {"model": "previous/model"},
                    }
                ),
                encoding="utf-8",
            )
            test_settings = replace(
                settings,
                paths=replace(settings.paths, processed_docs=processed_dir),
            )
            new_project_chunk = {
                "type": "code_gdscript",
                "source": str(project_dir / "scripts" / "player.gd"),
                "content": "Updated project code",
            }

            with (
                patch("setup_code_rag.load_app_settings", return_value=test_settings),
                patch("setup_code_rag.GodotDocsProcessor") as processor_factory,
                patch("setup_code_rag.EmbeddingsGenerator") as generator_factory,
                patch("setup_code_rag.resolve_docs_dir") as resolve_docs_dir,
                patch(
                    "sys.argv",
                    [
                        "setup_code_rag.py",
                        "--project-dir",
                        str(project_dir),
                        "--code-only",
                    ],
                ),
            ):
                processor_factory.return_value.process_code_files.return_value = [
                    new_project_chunk
                ]
                result = setup_code_rag.main()

            self.assertEqual(result, 0)
            processor_factory.return_value.process_code_files.assert_called_once()
            processor_factory.return_value.process_all_docs.assert_not_called()
            resolve_docs_dir.assert_not_called()
            generator_factory.return_value.generate_embeddings.assert_called_once()

            saved_chunks = json.loads(processed_chunks.read_text(encoding="utf-8"))
            self.assertIn(old_documentation_chunk, saved_chunks)
            self.assertIn(other_project_chunk, saved_chunks)
            self.assertIn(new_project_chunk, saved_chunks)
            self.assertNotIn(old_project_chunk, saved_chunks)
            saved_config = json.loads(
                (processed_dir / "index_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved_config["documentation"], previous_documentation_config)
            self.assertEqual(saved_config["embeddings"]["model"], settings.embeddings.model)

    def test_setup_reembeds_when_only_embedding_settings_change(self):
        settings = load_app_settings()
        with tempfile.TemporaryDirectory() as temporary_directory:
            processed_dir = Path(temporary_directory) / "processed"
            processed_dir.mkdir()
            (processed_dir / "processed_chunks.json").write_text("[]", encoding="utf-8")
            (processed_dir / "chunk_embeddings.npz").touch()
            (processed_dir / "chunk_metadata.json").write_text("[]", encoding="utf-8")
            (processed_dir / "index_config.json").write_text(
                json.dumps(
                    {
                        "documentation": {
                            "version": settings.godot_docs.version,
                            "language": settings.godot_docs.language,
                            "local_dir": str(settings.godot_docs.local_dir),
                        },
                        "embeddings": {
                            "model": "previous/model",
                            "max_chunk_length": settings.embeddings.max_chunk_length,
                            "overlap_tokens": settings.embeddings.overlap_tokens,
                        },
                    }
                ),
                encoding="utf-8",
            )
            test_settings = replace(
                settings,
                paths=replace(settings.paths, processed_docs=processed_dir),
            )

            with (
                patch("setup_code_rag.load_app_settings", return_value=test_settings),
                patch("setup_code_rag.GodotDocsProcessor") as processor_factory,
                patch("setup_code_rag.EmbeddingsGenerator") as generator_factory,
                patch("sys.argv", ["setup_code_rag.py", "--docs-only"]),
            ):
                result = setup_code_rag.main()

            self.assertEqual(result, 0)
            processor_factory.assert_not_called()
            generator_factory.return_value.generate_embeddings.assert_called_once()
            saved_config = json.loads(
                (processed_dir / "index_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved_config["embeddings"]["model"], settings.embeddings.model)


if __name__ == "__main__":
    unittest.main()
