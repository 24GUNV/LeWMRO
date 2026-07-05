import importlib

from gymnasium.envs.registration import registry


def test_core_modules_import_on_cpu():
    module_names = [
        "module",
        "jepa",
        "rollout_ranker",
        "learned_prefix_proposal",
        "goal_conditioned_prefix_proposal",
        "utils",
        "lewm_envs.registry",
    ]

    for module_name in module_names:
        assert importlib.import_module(module_name) is not None


def test_local_env_registration_is_idempotent():
    from lewm_envs.registry import register_envs

    register_envs()
    register_envs()

    assert "lewm/TwoRoomFarDoor-v0" in registry
    assert "lewm/PushTGate-v0" in registry
