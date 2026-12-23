"""``ovos.intent.disable`` acts on the session that the message carries.

OVOS-INTENT-4 §8.5: a disable under a named session suppresses the intent for
that session only. A disable under the default session is device-wide, because
every session inherits the default registrations (§11.2).
"""
import pytest
from ovos_bus_client.message import Message
from ovos_bus_client.session import Session
from ovos_spec_tools import SpecMessage
from ovos_utils.fakebus import FakeBus

from ovos_markov_pipeline import DomainMarkovPipeline, MarkovPipeline

CONFIG = {
    "order": 1,
    "kneser_ney": False,
    "backoff": False,
    "conf_high": 0.6,
    "conf_med": 0.4,
    "conf_low": 0.2,
    "instant_train": True,
}
INTENT = "timer.skill:set_timer"
TARGET = {"skill_id": "timer.skill", "intent_name": "set_timer"}
UTTERANCE = "set a timer for five minutes"
OTHER_INTENT = "timer.skill:list_alarms"
OTHER_TARGET = {"skill_id": "timer.skill", "intent_name": "list_alarms"}
OTHER_UTTERANCE = "which alarms are active"


def register(bus):
    bus.emit(Message(SpecMessage.INTENT_REGISTER_TEMPLATE.value, {
        **TARGET, "lang": "en-US",
        "samples": [UTTERANCE, "start a timer", "set a countdown timer"]}))


def register_other(bus):
    bus.emit(Message(SpecMessage.INTENT_REGISTER_TEMPLATE.value, {
        **OTHER_TARGET, "lang": "en-US",
        "samples": [OTHER_UTTERANCE, "show my alarms", "list every alarm"]}))


def register_legacy(bus):
    bus.emit(Message("padatious:register_intent", {
        "name": INTENT, "skill_id": "timer.skill", "lang": "en-US",
        "samples": [UTTERANCE, "start a timer", "set a countdown timer"]}))


def in_session(session_id):
    return {"session": Session(session_id).serialize()}


def toggle(pipeline, topic, session_id, target=TARGET):
    pipeline.bus.emit(Message(topic.value, target, in_session(session_id)))


def matches(pipeline, session_id, utterance=UTTERANCE, intent=INTENT):
    message = Message(SpecMessage.UTTERANCE.value, {}, in_session(session_id))
    match = pipeline.match_low([utterance], "en-US", message)
    return match is not None and match.match_type == intent


def other_matches(pipeline, session_id):
    return matches(pipeline, session_id, OTHER_UTTERANCE, OTHER_INTENT)


@pytest.fixture(params=[MarkovPipeline, DomainMarkovPipeline])
def pipeline(request):
    pipeline = request.param(FakeBus(), CONFIG)
    register(pipeline.bus)
    register_other(pipeline.bus)
    for session_id in ("session-one", "session-two", "default"):
        assert matches(pipeline, session_id)
        assert other_matches(pipeline, session_id)
    return pipeline


def test_disable_in_a_named_session_leaves_the_other_sessions(pipeline):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "session-one")
    assert not matches(pipeline, "session-one")
    assert matches(pipeline, "session-two")
    assert matches(pipeline, "default")


@pytest.mark.parametrize("session_id", ["session-one", "default"])
def test_disable_leaves_the_other_intents_of_the_skill(pipeline, session_id):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, session_id)
    assert not matches(pipeline, session_id)
    assert other_matches(pipeline, session_id)
    assert other_matches(pipeline, "session-two")


def test_enable_in_a_named_session_leaves_the_device_wide_disable(pipeline):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "default")
    toggle(pipeline, SpecMessage.INTENT_ENABLE, "session-one")
    assert not matches(pipeline, "session-one")
    assert not matches(pipeline, "default")


def test_disable_in_the_default_session_is_device_wide(pipeline):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "default")
    assert pipeline.disabled_intents == {INTENT}
    assert not matches(pipeline, "default")
    assert not matches(pipeline, "session-one")
    toggle(pipeline, SpecMessage.INTENT_ENABLE, "default")
    assert matches(pipeline, "default")
    assert matches(pipeline, "session-one")


@pytest.mark.parametrize("context", [
    {}, {"session": None}, {"session": {}}, {"session": {"session_id": None}},
])
def test_disable_without_a_session_id_is_device_wide(pipeline, context):
    pipeline.bus.emit(Message(SpecMessage.INTENT_DISABLE.value, TARGET, context))
    assert not matches(pipeline, "default")
    assert not matches(pipeline, "session-one")


@pytest.mark.parametrize("context", [
    {}, {"session": None}, {"session": {}}, {"session": {"session_id": None}},
])
def test_enable_without_a_session_id_re_arms_the_device(pipeline, context):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "default")
    pipeline.bus.emit(Message(SpecMessage.INTENT_ENABLE.value, TARGET, context))
    assert matches(pipeline, "default")
    assert matches(pipeline, "session-one")


def test_enable_re_arms_only_the_session_that_sent_it(pipeline):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "session-one")
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "session-two")
    toggle(pipeline, SpecMessage.INTENT_ENABLE, "session-one")
    assert matches(pipeline, "session-one")
    assert not matches(pipeline, "session-two")


def test_enable_in_the_default_session_leaves_the_named_session(pipeline):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "session-one")
    toggle(pipeline, SpecMessage.INTENT_ENABLE, "default")
    assert not matches(pipeline, "session-one")


@pytest.mark.parametrize("session_id", ["session-one", "default"])
@pytest.mark.parametrize("register_again", [register, register_legacy])
def test_re_registration_keeps_the_disable(pipeline, register_again, session_id):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, session_id)
    register_again(pipeline.bus)
    assert not matches(pipeline, session_id)
    # a device-wide disable reaches the second session, a named one does not
    assert matches(pipeline, "session-two") == (session_id != "default")


# The bus sends a deregistration on the OVOS-INTENT-4 topic and on the legacy
# topic. A direct call tests one handler at a time.
@pytest.mark.parametrize("session_id", ["session-one", "default"])
@pytest.mark.parametrize("handler,data", [
    ("handle_deregister_intent_spec", TARGET),
    ("handle_deregister_skill_spec", {"skill_id": "timer.skill"}),
    ("handle_detach_intent", {"intent_name": INTENT}),
    ("handle_detach_skill", {"skill_id": "timer.skill"}),
])
def test_deregistration_resets_the_disable(pipeline, handler, data, session_id):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, session_id)
    getattr(pipeline, handler)(Message("deregister", data))
    register(pipeline.bus)
    assert matches(pipeline, "session-one")


@pytest.mark.parametrize("session_id", ["session-one", "default"])
@pytest.mark.parametrize("handler,data", [
    ("handle_deregister_intent_spec", TARGET),
    ("handle_detach_intent", {"intent_name": INTENT}),
])
def test_deregistration_keeps_the_disable_of_another_intent(
        pipeline, handler, data, session_id):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, session_id, OTHER_TARGET)
    getattr(pipeline, handler)(Message("deregister", data))
    # the pipeline matches again when a registration trains the engine
    register(pipeline.bus)
    assert matches(pipeline, "session-one")
    assert not other_matches(pipeline, session_id)
    assert other_matches(pipeline, "session-two") == (session_id != "default")
