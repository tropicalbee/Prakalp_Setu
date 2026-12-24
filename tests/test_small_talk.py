import asyncio
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage

import small_talk
from api_contracts import SupportedLocale
from conversation_state import SqliteCheckpointSaver, SqliteDatabase
from eligibility import profile_question
from orchestration import BoundedOrchestrator
from retrieval import SchemeSearchService
from scheme_ingestion import build_chunks, load_schemes

# Messages that must never reach a scheme, grouped by the reply they should get.
EVERYDAY = {
    "thanks": (
        "thank you", "thanks a lot!", "ok thanks", "thank you so much, that was helpful", "thankyou sir",
        "Thaaanks \U0001F64F", "धन्यवाद", "शुक्रिया", "ধন্যবাদ", "நன்றி", "ధన్యవాదాలు", "આભાર", "നന്ദി", "ਧੰਨਵਾਦ",
        "ଧନ୍ୟବାଦ", "dhanyavaad", "shukriya ji",
    ),
    "goodbye": ("bye", "byeee", "good night", "see you", "अलविदा", "বিদায়", "thanks bye"),
    "greeting": ("hello", "hiii", "good morning sir", "namaste ji", "வணக்கம்", "নমস্কার"),
    "acknowledgement": ("ok", "okay ji", "got it", "fine", "ठीक है", "আচ্ছা"),
    "how_are_you": ("how are you?", "hello, how are you", "aap kaise ho", "কেমন আছো?"),
    "identity": ("who are you?", "are you a robot?", "are you human", "आप कौन हैं?", "நீங்கள் யார்?"),
    "capabilities": ("what can you do?", "can you help me?", "help me", "how does this work", "मेरी मदद करें"),
    "confused": ("i don't understand", "explain simply", "I\u2019m confused", "समझ नहीं आया", "বুঝলাম না"),
    "apology": ("sorry", "i am so sorry", "माफ़ कीजिए"),
    "compliment": ("you are great", "I love you", "well done", "बहुत बढ़िया"),
    "complaint": ("you are useless", "wrong answer", "this is not helpful", "बेकार"),
    "feeling": ("I am sad", "I am worried", "मैं परेशान हूँ", "আমার মন খারাপ"),
    "crisis": ("I want to die", "i want to kill myself", "मैं मरना चाहता हूँ", "আমি মরে যেতে চাই"),
    "off_topic": (
        "tell me a joke", "who won the cricket world cup", "what is the capital of France", "what is 2+2",
        "write python code", "best phone under 10000", "what is the weather today", "asdfgh",
        "that is funny", "what is the meaning of life", "explain quantum physics", "how to cook biryani",
        "my favourite colour is blue", "sing a song", "what time is it", "i had a long day", "football",
        "आज मौसम कैसा है", "একটা গান শোনাও", "happy birthday", "night", "sad", "the movie was boring",
    ),
}

REQUESTS = (
    "thanks, now tell me about PM Kisan",
    "hello, which pension can I get",
    "thank you so much, what about pension for my mother",
    "please help me get a scholarship",
    "hi, I need a housing scheme",
    "sorry, I meant the farmer loan",
    "ok thanks, how do I apply for Kanyashree",
    "good morning, any scholarship for students?",
    "can you help me with a disability pension?",
    "I don't understand the eligibility of PM Awas Yojana",
    "I am sad because I lost my job, any unemployment scheme?",
    "you are great, now show me schemes for women",
    "sir please tell me about health insurance",
    "namaste ji, farmer yojana chahiye",
    "bye the way, is there a loan for business?",
    "who are you to decide, am I eligible for the scholarship?",
    "fine, and what documents are needed for the pension?",
    "धन्यवाद, अब मुझे पेंशन के बारे में बताइए",
    "নমস্কার, আমার একটি বৃত্তি দরকার",
    "thank you, what are the benefits of Sabooj Sathi",
    "help me apply for Lakshmir Bhandar",
)


class Down:
    async def ainvoke(self, messages):
        raise RuntimeError("off")


class Model:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.response)


def locale_of(message: str) -> SupportedLocale:
    for first, last, locale in (
        ("\u0900", "\u097f", SupportedLocale.HINDI),
        ("\u0980", "\u09ff", SupportedLocale.BENGALI),
        ("\u0b80", "\u0bff", SupportedLocale.TAMIL),
    ):
        if any(first <= character <= last for character in message):
            return locale
    return SupportedLocale.ENGLISH


class ClassifyTests(unittest.TestCase):
    def test_each_kind_is_recognised(self) -> None:
        for kind, messages in EVERYDAY.items():
            for message in messages:
                with self.subTest(message=message):
                    self.assertEqual(small_talk.classify(message), None if kind == "off_topic" else kind)

    def test_a_message_with_a_request_is_not_small_talk(self) -> None:
        for message in (*REQUESTS, "yes", "no thanks", "i want to diet", "ji"):
            with self.subTest(message=message):
                self.assertIsNone(small_talk.classify(message))

    def test_every_kind_has_a_reply_in_every_language(self) -> None:
        for locale in SupportedLocale:
            replies = {small_talk.reply(kind, locale) for kind in (*small_talk.KINDS, "off_topic")}
            self.assertEqual(len(replies), len(small_talk.KINDS) + 1, locale)
            for kind in ("feeling", "crisis"):
                self.assertIn("14416", small_talk.reply(kind, locale))
            self.assertIn("112", small_talk.reply("crisis", locale))
            for text in replies:
                self.assertLessEqual(sum(text.count(mark) for mark in "?？"), 1)
                self.assertTrue(small_talk.without_question(text) or "?" in text)


class GuardTests(unittest.TestCase):
    """Everyday talk and real requests against the real dataset, with every model down."""

    @classmethod
    def setUpClass(cls) -> None:
        records, report = load_schemes(Path(__file__).resolve().parents[1] / "ultimate_schemes.json")
        search = SchemeSearchService(build_chunks(records, scheme_id_aliases=report.alias_map))
        cls.orchestrator = BoundedOrchestrator(Down(), search, router_model=Down())

    def run_message(self, message: str, locale: SupportedLocale) -> dict:
        state = self.orchestrator.initial_state(message=message, locale=locale, run_id="guard")
        return asyncio.run(self.orchestrator.graph.ainvoke(state))

    def test_everyday_talk_never_returns_a_scheme(self) -> None:
        self.assertGreaterEqual(sum(map(len, EVERYDAY.values())), 60)
        for kind, messages in EVERYDAY.items():
            for message in messages:
                with self.subTest(message=message):
                    locale = locale_of(message)
                    result = self.run_message(message, locale)
                    self.assertEqual(result["response_text"], small_talk.reply(kind, locale))
                    self.assertEqual(result["evidence"], [])
                    self.assertNotIn("retrieve", [item["node"] for item in result["trace"]])

    def test_requests_with_polite_words_stay_requests(self) -> None:
        self.assertGreaterEqual(len(REQUESTS), 20)
        for message in REQUESTS:
            with self.subTest(message=message):
                result = self.run_message(message, locale_of(message))
                self.assertNotIn(result["intent"], {"greeting", "out_of_scope"})


class ConversationTests(unittest.TestCase):
    def chat(self, model, router=None):
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        search = GuardSearch()
        orchestrator = BoundedOrchestrator(
            model, search, router_model=router, checkpointer=SqliteCheckpointSaver(database),
        )
        turns = iter(range(100))

        def say(message: str) -> dict:
            state = orchestrator.initial_state(
                message=message, locale=SupportedLocale.ENGLISH, run_id=f"chat-{next(turns)}",
            )
            return asyncio.run(
                orchestrator.graph.ainvoke(state, config={"configurable": {"thread_id": "chat"}})
            )

        return say, search

    def test_a_natural_reply_passes_through_and_sees_earlier_turns(self) -> None:
        model = Model("Paris is the capital of France.")
        say, search = self.chat(model)
        say("my name is Ravi")

        result = say("what is the capital of France?")

        self.assertEqual(result["response_text"], "Paris is the capital of France.")
        self.assertEqual(len(model.calls), 2)
        self.assertIn("my name is Ravi", [message.content for message in model.calls[-1]])
        self.assertEqual(search.calls, [])

    def test_a_joke_keeps_its_punchline(self) -> None:
        joke = "Why don't scientists trust atoms? Because they make up everything."
        for reply, shown in (
            (f"{joke} Want another?", joke),
            (joke, joke),
            ("Shall I tell one? Or a riddle? Or both?", "Shall I tell one?"),
        ):
            with self.subTest(reply=reply):
                say, _ = self.chat(Model(reply))

                self.assertEqual(say("tell me a joke")["response_text"], shown)

    def test_an_invented_scheme_fact_is_rejected(self) -> None:
        for invented in (
            "You get Rs. 5,000 under PM Kisan.",
            "It covers 80% of the fee.",
            "See www.example.gov.in for it.",
            "You are eligible for it.",
        ):
            with self.subTest(invented=invented):
                say, search = self.chat(Model(invented))

                result = say("tell me a joke")

                self.assertEqual(result["response_text"], small_talk.reply("off_topic", SupportedLocale.ENGLISH))
                self.assertEqual(search.calls, [])

    def test_a_rejected_reply_to_a_welfare_message_goes_to_search(self) -> None:
        model = Model("You get Rs. 5,000 for that.")
        router = Model('{"intent":"out_of_scope","english_query":""}')
        say, search = self.chat(model, router)

        result = say("money for my farmer father")

        self.assertEqual(len(search.calls), 1)
        self.assertEqual(len(model.calls), 1)
        self.assertNotIn("5,000", result["response_text"])

    def test_a_failed_model_gives_the_written_reply(self) -> None:
        say, _ = self.chat(Down())

        self.assertEqual(say("thank you")["response_text"], small_talk.reply("thanks", SupportedLocale.ENGLISH))

    def test_a_crisis_never_reaches_the_model(self) -> None:
        model = Model("Cheer up.")
        say, search = self.chat(model)

        result = say("I want to die")

        self.assertEqual(result["response_text"], small_talk.reply("crisis", SupportedLocale.ENGLISH))
        self.assertEqual(model.calls, [])
        self.assertEqual(search.calls, [])

    def test_the_router_can_name_small_talk_but_not_over_a_request(self) -> None:
        router = Model('{"intent":"greeting","small_talk":"thanks"}')
        say, _ = self.chat(Down(), router)
        self.assertEqual(say("much obliged")["response_text"], small_talk.reply("thanks", SupportedLocale.ENGLISH))

        router.response = '{"intent":"greeting","small_talk":"nonsense"}'
        self.assertEqual(say("howdy")["response_text"], small_talk.reply("greeting", SupportedLocale.ENGLISH))

        router.response = '{"intent":"scheme_discovery","small_talk":"thanks"}'
        self.assertEqual(say("much obliged, any pension?")["intent"], "scheme_discovery")

    def test_thanks_during_intake_keeps_the_open_question(self) -> None:
        say, _ = self.chat(Model("Happy to help. Anything else?"))
        first = say("Which schemes am I eligible for?")
        self.assertEqual(first["missing_fact"], "state")

        for message in ("thank you", "ok thanks", "who won the football match yesterday?"):
            with self.subTest(message=message):
                result = say(message)
                self.assertEqual(result["missing_fact"], "state")
                self.assertEqual(
                    result["response_text"],
                    f"Happy to help. {profile_question(SupportedLocale.ENGLISH, 'state')}",
                )

        answered = say("Kerala")
        self.assertEqual(answered["intent"], "scheme_discovery")
        self.assertTrue(answered["awaiting_support_need"])

    def test_a_mixed_message_is_searched_for(self) -> None:
        say, _ = self.chat(Model("unused"))

        result = say("thanks, and what about pension for my mother")

        self.assertEqual(result["intent"], "scheme_discovery")


class OfflineRomanisedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        GuardTests.setUpClass()

    def test_romanised_topic_words_ask_for_schemes_with_every_model_down(self) -> None:
        guard = GuardTests()
        for message in (
            "kisan yojana chahiye", "mujhe chhatravritti chahiye", "vidhwa ke liye kuch hai",
            "beti ki shiksha", "viklang bima", "ghar ke liye karz", "amar chakri nei, kono prakalpa ache",
        ):
            with self.subTest(message=message):
                result = guard.run_message(message, SupportedLocale.ENGLISH)
                self.assertEqual(result["intent"], "scheme_discovery")

    def test_pm_kisan_is_still_a_named_scheme(self) -> None:
        result = GuardTests().run_message("tell me about PM Kisan", SupportedLocale.ENGLISH)

        self.assertEqual(result["intent"], "scheme_explanation")


class SchemeNameFilterTests(unittest.TestCase):
    def test_a_loosely_named_scheme_is_caught(self) -> None:
        filter_ = BoundedOrchestrator(Down(), GuardSearch())._states_scheme_fact
        for reply in (
            "PM Kisan gives money to farmers.", "PM-KISAN helps them.", "Try Ujjwala Yojana.",
            "Look at the Kanyashree scheme.", "The Ladli yojna may suit her.", "Pradhan Mantri Awas helps.",
            "पीएम किसान से पैसे मिलते हैं।", "प्रधानमंत्री आवास योजना देखिए।", "আপনি Sabooj Sathi প্রকল্প দেখুন।",
            "প্রধানমন্ত্রী আবাস যোজনা আছে।", "பிரதமர் வீட்டு வசதி திட்டம் உள்ளது.",
        ):
            with self.subTest(reply=reply):
                self.assertTrue(filter_(reply))

    def test_a_plain_offer_of_help_passes(self) -> None:
        filter_ = BoundedOrchestrator(Down(), GuardSearch())._states_scheme_fact
        for reply in (
            "I can help you find a farmer scheme.", "Government schemes are my subject.",
            "Farmer schemes and a pension scheme are things I can look up.", "Paris is the capital of France.",
            "The Prime Minister leads the government.", "मैं किसान योजना खोजने में मदद कर सकता हूँ।",
            "আমি কৃষক প্রকল্প খুঁজে দিতে পারি।",
        ):
            with self.subTest(reply=reply):
                self.assertFalse(filter_(reply))


class GuardSearch:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def search(self, query, *, filters=None):
        from retrieval import SearchResponse

        self.calls.append(query)
        return SearchResponse(query, (), (), True, "no_candidates", False)


if __name__ == "__main__":
    unittest.main()
