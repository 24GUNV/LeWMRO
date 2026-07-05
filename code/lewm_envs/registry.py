from gymnasium.envs.registration import register, registry


def _safe_register(env_id: str, entry_point: str) -> None:
    if env_id in registry:
        return
    register(id=env_id, entry_point=entry_point)


def register_envs() -> None:
    _safe_register(
        "lewm/TwoRoomFarDoor-v0",
        "lewm_envs.two_room_variants:TwoRoomFarDoorEnv",
    )
    _safe_register(
        "lewm/PushTGate-v0",
        "lewm_envs.pusht_variants:PushTGateEnv",
    )

