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


def register(bus):
    bus.emit(Message(SpecMessage.INTENT_REGISTER_TEMPLATE.value, {
        **TARGET, "lang": "en-US",
        "samples": [UTTERANCE, "start a timer", "set a countdown timer"]}))


def in_session(session_id):
    return {"session": Session(session_id).serialize()}


def toggle(pipeline, topic, session_id):
    pipeline.bus.emit(Message(topic.value, TARGET, in_session(session_id)))


def matches(pipeline, session_id):
    message = Message("ovos.utterance.handle", {}, in_session(session_id))
    match = pipeline.match_low([UTTERANCE], "en-US", message)
    return match is not None and match.match_type == INTENT


@pytest.fixture(params=[MarkovPipeline, DomainMarkovPipeline])
def pipeline(request):
    pipeline = request.param(FakeBus(), CONFIG)
    register(pipeline.bus)
    assert matches(pipeline, "session-one")
    assert matches(pipeline, "session-two")
    assert matches(pipeline, "default")
    return pipeline


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="ovos-markov-pipeline-plugin#20")
def test_disable_in_a_named_session_leaves_the_other_sessions(pipeline):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "session-one")
    assert not matches(pipeline, "session-one")
    assert matches(pipeline, "session-two")
    assert matches(pipeline, "default")


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="ovos-markov-pipeline-plugin#20")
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


def test_disable_without_a_session_is_device_wide(pipeline):
    pipeline.bus.emit(Message(SpecMessage.INTENT_DISABLE.value, TARGET))
    assert not matches(pipeline, "default")
    assert not matches(pipeline, "session-one")


def test_enable_re_arms_the_session(pipeline):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "session-one")
    toggle(pipeline, SpecMessage.INTENT_ENABLE, "session-one")
    assert matches(pipeline, "session-one")


def test_re_registration_keeps_the_disable(pipeline):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "session-one")
    register(pipeline.bus)
    assert not matches(pipeline, "session-one")


@pytest.mark.parametrize("topic,data", [
    (SpecMessage.INTENT_DEREGISTER.value, TARGET),
    (SpecMessage.SKILL_DEREGISTER.value, {"skill_id": "timer.skill"}),
    ("detach_intent", {"intent_name": INTENT}),
    ("detach_skill", {"skill_id": "timer.skill"}),
])
def test_deregistration_resets_the_disable(pipeline, topic, data):
    toggle(pipeline, SpecMessage.INTENT_DISABLE, "session-one")
    pipeline.bus.emit(Message(topic, data))
    register(pipeline.bus)
    assert matches(pipeline, "session-one")
