from navigation.navigation_decision import NavigationDecisionLayer, NavigationSource
from navigation.navigation_goal import NavigationGoal


def test_vla_is_primary():
    layer = NavigationDecisionLayer()
    vla = NavigationGoal(x=2.0, y=0.0, source="vla")
    grounding = NavigationGoal(x=3.0, y=0.0, source="grounding")
    result = layer.choose(vla_goal=vla, grounding_goal=grounding)
    assert result.source == NavigationSource.VLA
    assert result.goal == vla
    assert not result.should_stop


def test_grounding_used_when_vla_missing():
    layer = NavigationDecisionLayer()
    grounding = NavigationGoal(x=3.0, y=0.0, source="grounding")
    result = layer.choose(vla_goal=None, grounding_goal=grounding)
    assert result.source == NavigationSource.GROUNDING_FALLBACK
    assert result.goal == grounding
    assert not result.should_stop


def test_grounding_used_when_vla_invalid():
    layer = NavigationDecisionLayer()
    invalid_vla = NavigationGoal(x=100.0, y=0.0, source="vla")
    grounding = NavigationGoal(x=3.0, y=0.0, source="grounding")
    result = layer.choose(vla_goal=invalid_vla, grounding_goal=grounding)
    assert result.source == NavigationSource.GROUNDING_FALLBACK
    assert result.goal == grounding


def test_stop_when_neither_source_valid():
    layer = NavigationDecisionLayer()
    result = layer.choose(vla_goal=None, grounding_goal=None)
    assert result.source == NavigationSource.NONE
    assert result.goal is None
    assert result.should_stop
