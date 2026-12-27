from ..config import Settings, integration_setting
from .base import Connector, MockConnector, MockJiraConnector, MockTestRailConnector

MOCK_CONNECTORS = {"mock": MockConnector, "mock_jira": MockJiraConnector, "mock_testrail": MockTestRailConnector}
REQUIRED_SETTINGS = {
    "jira": ("JIRA_BASE_URL", "JIRA_EMAIL", "JIRA_API_TOKEN", "JIRA_PROJECT_KEY"),
    "testrail": ("TESTRAIL_BASE_URL", "TESTRAIL_USER", "TESTRAIL_API_KEY"),
}


class IntegrationConfigError(ValueError):
    pass


def get_connector(kind: str, s: Settings) -> Connector:
    if kind in MOCK_CONNECTORS:
        return MOCK_CONNECTORS[kind](s.data_dir / "exports")
    if kind not in REQUIRED_SETTINGS:
        raise ValueError(
            f"Unsupported integration {kind!r}. "
            "Choose one of: mock, jira, testrail."
        )
    missing = [name for name in REQUIRED_SETTINGS[kind] if not integration_setting(name).strip()]
    if missing:
        raise IntegrationConfigError(
            f"Missing {kind} integration configuration: {', '.join(missing)}"
        )
    if kind == "jira":
        from .jira import JiraConnector
        return JiraConnector()
    from .testrail import TestRailConnector
    return TestRailConnector()
