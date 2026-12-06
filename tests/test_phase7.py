import unittest

from modules.learning.topics import TOPICS, search_topics
from modules.learning.quiz import QUIZ_QUESTIONS, validate_quiz
from modules.learning.interactive import create_workflow_diagram


class Phase7Tests(unittest.TestCase):
    def test_topics_exist(self):
        self.assertIn("Image Processing", TOPICS)
        self.assertIn("Classical Computer Vision", TOPICS)
        self.assertIn("Deep Learning and AI", TOPICS)
        self.assertGreater(sum(len(items) for items in TOPICS.values()), 30)

    def test_topic_search(self):
        matches = search_topics("Canny")
        self.assertTrue(matches)
        self.assertTrue(any(title == "Canny algorithm" for _, title, _ in matches))

    def test_quiz_answers(self):
        count = validate_quiz()
        self.assertEqual(count, len(QUIZ_QUESTIONS))

    def test_workflow_diagram(self):
        steps = create_workflow_diagram("Canny Edge Detection")
        self.assertGreater(len(steps), 3)
        self.assertIn("Hysteresis thresholding", steps)


if __name__ == "__main__":
    unittest.main()
