"""The paper's words for data values, and their display labels."""

EXPERIMENTS = ("exp2", "exp1")
MODELS = ("deepseek_v4_1", "glm_5_3", "mistral_5_flash")
MODEL_TAG = {
    "dsv41": "deepseek_v4_1",
    "glm53": "glm_5_3",
    "mistral5": "mistral_5_flash",
}
MODES = ("one_change", "zero_shot")
ROUNDS = ("extended", "three_model")
# the campaign's record of a version; a running or pending version of a stopped campaign
STATUSES = ("scored", "failed", "cut", "not_run")
CAMPAIGN_STATUS = {
    "scored": "scored",
    "failed": "failed",
    "running": "cut",
    "pending": "not_run",
}
# the rulebook's features, in its order (scripts/policy_finder/labeling/rulebook.md)
FEATURES = (
    "fixed standard",
    "relative standard",
    "graded amount",
    "flat amount",
    "limit on amount",
    "round dependence",
    "switching dependence",
    "history dependence",
)
NO_FEATURE = "none of these"
ITEMS = ("rule", "change")
# the labelling's kinds of change (first rule: a zero-shot rule, not a change)
CHANGE_KINDS = ("first punishment", "values only", "rated")
# the operation the agent's note states
OPERATIONS = ("add", "remove", "modify", "replace")

LABEL = {
    "exp2": "two-group setting",
    "exp1": "one-group setting",
    "deepseek_v4_1": "DeepSeek-V4.1",
    "glm_5_3": "GLM-5.3",
    "mistral_5_flash": "Mistral-5-flash",
    **{feature: feature.capitalize() for feature in FEATURES},
}
