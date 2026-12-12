"""Regression tests for prompt formatting without loading model weights."""

import runpy
import unittest
from pathlib import Path

# The conversation module has no ML dependencies; importing the models package
# would load torch and transformers.
conversation = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "deepseek_vl2/models/conversation.py")
)
get_conv_template = conversation["get_conv_template"]
Conversation = conversation["Conversation"]


class DeepSeekV2PromptTests(unittest.TestCase):
    def test_new_conversation_defaults_are_usable_and_isolated(self):
        first = Conversation(name="custom")
        second = Conversation(name="other")
        self.assertEqual(tuple(first.roles), ("USER", "ASSISTANT"))
        first.append_message(first.roles[0], "Hello")
        first.append_message(first.roles[1], "World")
        self.assertEqual(first.get_prompt(), "USER: Hello\nASSISTANT: World\n")
        self.assertEqual(list(second.messages), [])

    def test_copy_isolates_custom_mutable_roles(self):
        original = Conversation(name="custom", roles=["USER", "ASSISTANT"])
        copied = original.copy()
        copied.roles[0] = "OTHER"
        self.assertEqual(original.roles[0], "USER")

    def test_registered_roles(self):
        conv = get_conv_template("deepseekv2")
        conv.append_message(conv.roles[0], "First question")
        conv.append_message(conv.roles[1], "First answer")
        conv.append_message(conv.roles[0], "Second question")
        conv.append_message(conv.roles[1], None)
        self.assertEqual(
            conv.get_prompt(),
            "<｜sft▁begin｜>\nFirst question\n<｜sft▁end｜>"
            "First answer<｜end▁of▁sentence｜>"
            "<｜sft▁begin｜>\nSecond question\n<｜sft▁end｜>",
        )

    def test_legacy_and_lowercase_user_roles(self):
        for user_role in ("User", "user"):
            with self.subTest(role=user_role):
                conv = get_conv_template("deepseekv2")
                conv.append_message(user_role, "Question")
                conv.append_message("Assistant", "Answer")
                self.assertEqual(
                    conv.get_prompt(),
                    "<｜sft▁begin｜>\nQuestion\n<｜sft▁end｜>"
                    "Answer<｜end▁of▁sentence｜>",
                )

    def test_copies_do_not_share_stop_criteria(self):
        first = get_conv_template("deepseekv2")
        second = get_conv_template("deepseekv2")
        first.stop_str.append("new marker")
        first.stop_token_ids.append(42)
        self.assertNotIn("new marker", second.stop_str)
        self.assertNotIn(42, second.stop_token_ids)

    def test_default_template_unchanged(self):
        conv = get_conv_template("deepseek")
        conv.append_message(conv.roles[0], "Question")
        conv.append_message(conv.roles[1], None)
        self.assertEqual(
            conv.get_prompt(), "<|User|>: Question\n\n<|Assistant|>:"
        )


if __name__ == "__main__":
    unittest.main()
