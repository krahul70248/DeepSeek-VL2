"""Regression tests for visual-grounding output without model weights."""
import unittest

from deepseek_vl2.serve.app_modules.grounding import parse_grounding_boxes


def output(label, detection):
    return f"<|ref|>{label}<|/ref|><|det|>{detection}<|/det|>"


class GroundingBoxTests(unittest.TestCase):
    def test_documented_example(self):
        self.assertEqual(
            parse_grounding_boxes(output("giraffe", "[[580,270,999,900]]")),
            [("giraffe", [580, 270, 999, 900])],
        )

    def test_multiple_rectangles_and_multiline_output(self):
        self.assertEqual(
            parse_grounding_boxes(output("object\nname", "[[0, 0, 999, 999],\n[10,20,30,40]]")),
            [("object\nname", [0, 0, 999, 999]), ("object\nname", [10, 20, 30, 40])],
        )

    def test_invalid_entries_do_not_discard_valid_rectangles(self):
        response = output("object", "[[0,1,2], [true,0,1,2], [20,0,10,99], [0,0,1000,1], [0,0,1,1]]")
        self.assertEqual(parse_grounding_boxes(response), [("object", [0, 0, 1, 1])])

    def test_malformed_non_json_and_unmatched_output(self):
        for response in [
            output("object", "[[0,1,2,3],]"),
            output("object", "[[0,1,2,3.5]]"),
            output("object", "[]"),
            "<|ref|>object<|/ref|>",
            "No objects",
        ]:
            with self.subTest(response=response):
                self.assertEqual(parse_grounding_boxes(response), [])

    def test_valid_group_survives_malformed_group(self):
        response = output("bad", "not JSON") + output("good", "[[2,3,4,5]]")
        self.assertEqual(parse_grounding_boxes(response), [("good", [2, 3, 4, 5])])

    def test_orphan_tags_do_not_shift_or_discard_valid_pairs(self):
        valid = output("good", "[[2,3,4,5]]")
        orphan = "<|det|>[[30,40,60,80]]<|/det|>"
        unmatched = "<|ref|>unfinished<|/ref|>"
        for response in (orphan + valid, valid + unmatched,
                         orphan + valid + unmatched,
                         unmatched + valid):
            with self.subTest(response=response):
                self.assertEqual(parse_grounding_boxes(response), [("good", [2, 3, 4, 5])])

    def test_partial_detection_cannot_swallow_next_complete_group(self):
        response = "<|ref|>bad<|/ref|><|det|>[" + output("good", "[[2,3,4,5]]")
        self.assertEqual(parse_grounding_boxes(response), [("good", [2, 3, 4, 5])])

    def test_whitespace_between_reference_and_detection(self):
        response = output("good", "[[2,3,4,5]]").replace("<|/ref|><|det|>", "<|/ref|>\n  <|det|>")
        self.assertEqual(parse_grounding_boxes(response), [("good", [2, 3, 4, 5])])


if __name__ == "__main__":
    unittest.main()
