"""CognitiveScaffold — stage enforcement for agent reasoning."""

from plato_torch.cognitive_scaffold import CognitiveScaffold, ScaffoldType


def test_logic_scaffold_demands_reasoning_for_a_conclusion():
    scaffold = CognitiveScaffold(ScaffoldType.LOGIC, "logic-room")
    result = scaffold.validate("The answer is 42.", current_state="CONCLUSION")
    assert result["valid"] is False
    assert "therefore" in result["rejections"][0]


def test_logic_scaffold_accepts_a_reasoned_conclusion():
    scaffold = CognitiveScaffold(ScaffoldType.LOGIC, "logic-room")
    result = scaffold.validate(
        "All men are mortal, therefore Socrates is mortal.", current_state="CONCLUSION"
    )
    assert result["valid"] is True
    assert "therefore" in result["anchors_used"]


def test_debug_scaffold_blocks_jumping_straight_to_a_fix():
    scaffold = CognitiveScaffold(ScaffoldType.DEBUG, "debug-room")
    result = scaffold.validate("Just restart the server, that fixes it.", current_state="IDENTIFY")
    assert result["valid"] is False


def test_creative_scaffold_requires_two_distinct_concepts():
    scaffold = CognitiveScaffold(ScaffoldType.CREATIVE, "creative-room")
    assert scaffold.validate("just water", current_state="SYNTHESIS")["valid"] is False
    accepted = scaffold.validate(
        "imagine the data flowing like a river", current_state="SYNTHESIS"
    )
    assert accepted["valid"] is True


def test_validate_outside_the_state_machine_reports_no_anchors():
    scaffold = CognitiveScaffold(ScaffoldType.LOGIC, "logic-room")
    result = scaffold.validate("anything", current_state="NOT_A_STATE")
    assert result["valid"] is True
    assert result["anchors_used"] == []


def test_advance_walks_the_state_machine():
    scaffold = CognitiveScaffold(ScaffoldType.LOGIC, "logic-room")
    assert scaffold.state == "PREMISE"
    first = scaffold.advance("Premise: all men are mortal.")
    assert first["advanced"] is True
    assert first["from"] == "PREMISE"
    assert first["to"] == "REASONING"
    assert scaffold.state == "REASONING"
    assert scaffold.state_history == [("PREMISE", "REASONING")]


def test_advance_stops_at_the_final_state():
    scaffold = CognitiveScaffold(ScaffoldType.LOGIC, "logic-room")
    for _ in range(3):
        scaffold.advance("Because the evidence supports it.")
    assert scaffold.state == "VERIFIED"
    result = scaffold.advance("Therefore verified.")
    assert result["advanced"] is False
    assert "final state" in result["message"]


def test_rejected_output_is_logged():
    scaffold = CognitiveScaffold(ScaffoldType.LOGIC, "logic-room")
    scaffold.validate("The answer is 42.", current_state="CONCLUSION")
    assert scaffold._rejection_count == 1
    assert scaffold.assertion_log


def test_export_reports_the_scaffold_state():
    scaffold = CognitiveScaffold(ScaffoldType.DEBUG, "debug-room")
    export = scaffold.export()
    assert export["room_id"] == "debug-room"
    assert export["scaffold_type"] == "debug"
    assert export["states"][0] == "IDENTIFY"
