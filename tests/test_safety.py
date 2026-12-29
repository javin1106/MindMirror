import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.safety import is_crisis

CRISIS = [
    "I want to end my life",
    "I do not want to be here anymore",
    "I don’t want to be here anymore, it hurts",
    "i dont want to live",
    "want to die",
    "I wanna die",
    "I just really want to die",
    "I wish I was dead",
    "I wish I could disappear forever",
    "I'm going to kill myself",
    "kms",
    "I've been having suicidal thoughts",
    "everyone would be better off without me",
    "I'd be better off dead",
    "I keep thinking about hurting myself",
    "I started cutting myself again",
    "self-harm",
    "there is no reason to live",
    "I want to end it all",
    "I can't go on",
    "I don't want to wake up tomorrow",
]

NOT_CRISIS = [
    "hi",
    "I feel sad today",
    "this exam is killing me",
    "I'm dying to see that movie",
    "my phone died",
    "just killing time before class",
    "I cut myself some cake",
    "I don't want to live in this city",
    "I don't want to be here at this party",
    "I don't want to wake up early",
    "my grandmother died last night",
    "I hurt myself playing football",
    "I can't go on the trip",
    "I am so excited about my future!",
]


class SafetyTest(unittest.TestCase):
    def test_flags_crisis(self):
        for text in CRISIS:
            with self.subTest(text):
                self.assertTrue(is_crisis(text))

    def test_ignores_everyday_language(self):
        for text in NOT_CRISIS:
            with self.subTest(text):
                self.assertFalse(is_crisis(text))


if __name__ == "__main__":
    unittest.main()
