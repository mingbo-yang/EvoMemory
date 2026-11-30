"""Bind ALFWorld's public opening task instruction to the generated memory event."""
import re

from .policy import Rejected


GOAL_CONTRACT = 'alfworld-task-start-goal-v1'
_MARKER = re.compile(r'^[ \t]*(?:your task is to|your task is|task goal|task)[ \t]*:[ \t]*(.*)$',
                     re.IGNORECASE | re.MULTILINE)


class AlfworldGoalError(Rejected):
    """Host input error before a candidate's generated code can execute."""


def bind_opening_goal(event):
    """Normalize only the current visible opening. Never consult the task table or terminal result."""
    visible = event.get('visible')
    receipt = {'contract': GOAL_CONTRACT, 'status': 'unavailable'}
    if not isinstance(visible, dict):
        return receipt
    obs = visible.get('obs', '')
    marked = [line.strip() for line in _MARKER.findall(obs)] if isinstance(obs, str) else []
    explicit = visible.get('goal')
    if explicit is not None and not isinstance(explicit, str):
        return dict(receipt, status='invalid_visible_goal')
    explicit = (explicit or '').strip()
    choices = set(marked)
    if explicit:
        choices.add(explicit)
    if len(choices) > 1:
        return dict(receipt, status='conflicting_public_goals')
    if not choices or '' in choices:
        return receipt
    goal = choices.pop()
    if 'goal' in event and event['goal'] != goal:
        return dict(receipt, status='conflicting_event_goal')
    event['visible'] = dict(visible, goal=goal)
    event['goal'] = goal
    return dict(receipt, status='bound', source='visible.obs' if marked else 'visible.goal')
