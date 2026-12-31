# -*- coding: utf-8 -*-
"""模块 7 合成故障事件场景：重复、乱序、删除、旧版本、非法事件。

事件序列由真实基线边和节点确定性生成，所有事件都标注为合成实验事件；
固定事件时间从 2026-01-01T00:00:00Z 开始逐条递增，仅代表实验注入顺序，
不代表真实历史时间线。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from src.streaming.protocol import make_event


def _iso_time(step: int) -> str:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return (base + timedelta(seconds=step)).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def build_fault_scenario(
    edges: Iterable[tuple[int, int]],
    dataset: str = "livejournal_e1",
) -> dict[str, Any]:
    """在真实基线边上构造一套可重复的合成故障事件序列。"""
    sorted_edges = sorted(set(edges))
    if len(sorted_edges) < 6:
        raise ValueError("构造故障场景至少需要 6 条唯一边")
    edge_set = set(sorted_edges)
    nodes: list[int] = sorted({node for edge in sorted_edges for node in edge})
    if len(nodes) < 8:
        raise ValueError("构造故障场景至少需要 8 个节点")

    used_pairs: set[tuple[int, int]] = set()

    def find_new_pair() -> tuple[int, int]:
        # 真实图很稀疏，从前部节点扫描即可快速找到尚未存在的关系。
        scan = nodes[:400] if len(nodes) > 400 else nodes
        for src in scan:
            for dst in nodes:
                pair = (src, dst)
                if src == dst or pair in edge_set or pair in used_pairs:
                    continue
                used_pairs.add(pair)
                return pair
        raise RuntimeError("找不到可用于故障场景的新关系对")

    def find_reciprocal_new_pair() -> tuple[int, int]:
        for src, dst in sorted_edges:
            reverse = (dst, src)
            if reverse in edge_set or reverse in used_pairs or src == dst:
                continue
            used_pairs.add(reverse)
            return reverse
        raise RuntimeError("找不到反向边已存在的关系对")

    events: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    coverage: dict[str, list[str]] = {}
    step = 0

    def next_time() -> str:
        nonlocal step
        value = _iso_time(step)
        step += 1
        return value

    def append_event(
        raw: dict[str, Any],
        *,
        fault_type: str,
        expected_status: str,
        category: str,
        description: str,
    ) -> None:
        events.append(raw)
        metas.append(
            {
                "inject_seq": len(events) - 1,
                "event_id": raw.get("event_id") if isinstance(raw, dict) else None,
                "fault_type": fault_type,
                "expected_status": expected_status,
                "category": category,
                "description": description,
            }
        )
        coverage.setdefault(category, [])
        event_id = raw.get("event_id") if isinstance(raw, dict) else None
        if isinstance(event_id, str):
            coverage[category].append(event_id)

    # 1. 同一 add 重复发送
    src0, dst0 = sorted_edges[0]
    add_existing = make_event(
        event_id="evt-001-add-existing",
        dataset=dataset,
        operation="add",
        src=src0,
        dst=dst0,
        version=1,
        event_time=next_time(),
    )
    append_event(
        add_existing,
        fault_type="same_add_repeated",
        expected_status="accepted",
        category="same_add_repeated",
        description="对基线已存在关系发送更高版本 add",
    )
    append_event(
        dict(add_existing),
        fault_type="same_add_repeated",
        expected_status="duplicate",
        category="same_add_repeated",
        description="重复发送同一 add（相同 event_id）",
    )

    # 2. 删除 + 重复删除 + 旧版本晚到
    src1, dst1 = sorted_edges[1]
    delete_existing = make_event(
        event_id="evt-002-delete-existing",
        dataset=dataset,
        operation="delete",
        src=src1,
        dst=dst1,
        version=2,
        event_time=next_time(),
    )
    append_event(
        delete_existing,
        fault_type="delete",
        expected_status="accepted",
        category="delete_tombstone",
        description="删除基线关系并写入 tombstone",
    )
    append_event(
        dict(delete_existing),
        fault_type="same_delete_repeated",
        expected_status="duplicate",
        category="same_delete_repeated",
        description="重复发送同一 delete（相同 event_id）",
    )
    append_event(
        make_event(
            event_id="evt-003-old-add-after-delete",
            dataset=dataset,
            operation="add",
            src=src1,
            dst=dst1,
            version=1,
            event_time=next_time(),
        ),
        fault_type="old_version_late",
        expected_status="stale",
        category="old_version_late",
        description="旧版本 add 晚于新版本 delete 到达，不能覆盖 tombstone",
    )

    # 3. 删除先于新增到达
    src2, dst2 = find_new_pair()
    append_event(
        make_event(
            event_id="evt-004-delete-before-add",
            dataset=dataset,
            operation="delete",
            src=src2,
            dst=dst2,
            version=2,
            event_time=next_time(),
        ),
        fault_type="delete_before_add",
        expected_status="accepted",
        category="delete_before_add",
        description="尚不存在的关系先收到 delete v2，写入 tombstone",
    )
    append_event(
        make_event(
            event_id="evt-005-add-old-after-delete",
            dataset=dataset,
            operation="add",
            src=src2,
            dst=dst2,
            version=1,
            event_time=next_time(),
        ),
        fault_type="delete_before_add",
        expected_status="stale",
        category="delete_before_add",
        description="迟到的 add v1 不能复活已 tombstone 的关系",
    )

    # 4. 乱序版本合并：先 v3 后 v2，旧版本不能覆盖新版本
    src3, dst3 = find_new_pair()
    append_event(
        make_event(
            event_id="evt-006-add-v3",
            dataset=dataset,
            operation="add",
            src=src3,
            dst=dst3,
            version=3,
            event_time=next_time(),
        ),
        fault_type="out_of_order_merge",
        expected_status="accepted",
        category="out_of_order_merge",
        description="新关系先到 add v3",
    )
    append_event(
        make_event(
            event_id="evt-007-add-v2-late",
            dataset=dataset,
            operation="add",
            src=src3,
            dst=dst3,
            version=2,
            event_time=next_time(),
        ),
        fault_type="out_of_order_merge",
        expected_status="stale",
        category="out_of_order_merge",
        description="较旧 add v2 晚到，被版本控制拒绝",
    )

    # 5. 互惠关系增量更新
    src4, dst4 = find_reciprocal_new_pair()
    append_event(
        make_event(
            event_id="evt-008-reciprocal-add",
            dataset=dataset,
            operation="add",
            src=src4,
            dst=dst4,
            version=1,
            event_time=next_time(),
        ),
        fault_type="reciprocity_update",
        expected_status="accepted",
        category="reciprocity_change",
        description="新增反向边形成互惠关系",
    )
    append_event(
        make_event(
            event_id="evt-009-reciprocal-delete",
            dataset=dataset,
            operation="delete",
            src=src4,
            dst=dst4,
            version=2,
            event_time=next_time(),
        ),
        fault_type="reciprocity_update",
        expected_status="accepted",
        category="reciprocity_change",
        description="删除反向边撤销互惠关系",
    )

    # 6. 删除先到，但更新的 add 版本后到：新版本胜出
    src5, dst5 = find_new_pair()
    append_event(
        make_event(
            event_id="evt-010-delete-v2-first",
            dataset=dataset,
            operation="delete",
            src=src5,
            dst=dst5,
            version=2,
            event_time=next_time(),
        ),
        fault_type="out_of_order_merge",
        expected_status="accepted",
        category="newer_version_supersedes",
        description="delete v2 先建立 tombstone",
    )
    append_event(
        make_event(
            event_id="evt-011-add-v3-newer",
            dataset=dataset,
            operation="add",
            src=src5,
            dst=dst5,
            version=3,
            event_time=next_time(),
        ),
        fault_type="out_of_order_merge",
        expected_status="accepted",
        category="newer_version_supersedes",
        description="更高版本 add v3 后到并恢复关系",
    )

    # 7. 同版本冲突（event_id 不同，version 相同）
    src6, dst6 = find_new_pair()
    append_event(
        make_event(
            event_id="evt-012-version-conflict-a",
            dataset=dataset,
            operation="add",
            src=src6,
            dst=dst6,
            version=5,
            event_time=next_time(),
        ),
        fault_type="version_conflict",
        expected_status="accepted",
        category="version_conflict",
        description="先到 add v5",
    )
    append_event(
        make_event(
            event_id="evt-013-version-conflict-b",
            dataset=dataset,
            operation="delete",
            src=src6,
            dst=dst6,
            version=5,
            event_time=next_time(),
        ),
        fault_type="version_conflict",
        expected_status="version_conflict",
        category="version_conflict",
        description="同版本不同 event_id 被拒绝，不能覆盖原状态",
    )

    # 8. 正常新增后删除，验证边和度数可撤销
    src7, dst7 = find_new_pair()
    append_event(
        make_event(
            event_id="evt-014-normal-add",
            dataset=dataset,
            operation="add",
            src=src7,
            dst=dst7,
            version=1,
            event_time=next_time(),
        ),
        fault_type="delete",
        expected_status="accepted",
        category="delete_tombstone",
        description="正常新增一条合成关系",
    )
    append_event(
        make_event(
            event_id="evt-015-normal-delete",
            dataset=dataset,
            operation="delete",
            src=src7,
            dst=dst7,
            version=2,
            event_time=next_time(),
        ),
        fault_type="delete",
        expected_status="accepted",
        category="delete_tombstone",
        description="删除刚新增的合成关系并保留 tombstone",
    )

    # 9. 非法事件：缺失字段、非法端点、自环、错误类型等
    invalid_src, invalid_dst = nodes[0], nodes[1]
    base_invalid = make_event(
        event_id="evt-invalid-missing-version",
        dataset=dataset,
        operation="add",
        src=invalid_src,
        dst=invalid_dst,
        version=1,
        event_time=next_time(),
    )
    missing_version = dict(base_invalid)
    missing_version.pop("version")
    append_event(
        missing_version,
        fault_type="invalid_missing_field",
        expected_status="invalid",
        category="invalid_endpoint_or_missing_field",
        description="缺少 version 字段",
    )

    missing_event_id = dict(base_invalid)
    missing_event_id.pop("event_id")
    append_event(
        missing_event_id,
        fault_type="invalid_missing_field",
        expected_status="invalid",
        category="invalid_endpoint_or_missing_field",
        description="缺少 event_id 字段",
    )

    missing_synthetic = dict(base_invalid)
    missing_synthetic.pop("is_synthetic")
    append_event(
        missing_synthetic,
        fault_type="invalid_missing_field",
        expected_status="invalid",
        category="invalid_endpoint_or_missing_field",
        description="缺少 is_synthetic 标志",
    )

    append_event(
        make_event(
            event_id="evt-invalid-operation",
            dataset=dataset,
            operation="update",
            src=invalid_src,
            dst=invalid_dst,
            version=1,
            event_time=next_time(),
        ),
        fault_type="invalid_operation",
        expected_status="invalid",
        category="invalid_operation",
        description="operation 不是 add/delete",
    )
    append_event(
        make_event(
            event_id="evt-invalid-negative-src",
            dataset=dataset,
            operation="add",
            src=-1,
            dst=invalid_dst,
            version=1,
            event_time=next_time(),
        ),
        fault_type="invalid_endpoint",
        expected_status="invalid",
        category="invalid_endpoint_or_missing_field",
        description="负节点 ID",
    )
    append_event(
        make_event(
            event_id="evt-invalid-self-loop",
            dataset=dataset,
            operation="add",
            src=invalid_src,
            dst=invalid_src,
            version=1,
            event_time=next_time(),
        ),
        fault_type="invalid_endpoint",
        expected_status="invalid",
        category="invalid_endpoint_or_missing_field",
        description="自环关系端点",
    )
    string_src = make_event(
        event_id="evt-invalid-string-src",
        dataset=dataset,
        operation="add",
        src=invalid_src,
        dst=invalid_dst,
        version=1,
        event_time=next_time(),
    )
    string_src["src"] = str(invalid_src)
    append_event(
        string_src,
        fault_type="invalid_endpoint",
        expected_status="invalid",
        category="invalid_endpoint_or_missing_field",
        description="src 是字符串而不是整数",
    )
    append_event(
        make_event(
            event_id="evt-invalid-version-zero",
            dataset=dataset,
            operation="add",
            src=invalid_src,
            dst=invalid_dst,
            version=0,
            event_time=next_time(),
        ),
        fault_type="invalid_version",
        expected_status="invalid",
        category="invalid_endpoint_or_missing_field",
        description="version 不是正整数",
    )
    invalid_time = make_event(
        event_id="evt-invalid-event-time",
        dataset=dataset,
        operation="add",
        src=invalid_src,
        dst=invalid_dst,
        version=1,
        event_time=next_time(),
    )
    invalid_time["event_time"] = "2026/01/01 00:00:00"
    append_event(
        invalid_time,
        fault_type="invalid_event_time",
        expected_status="invalid",
        category="invalid_endpoint_or_missing_field",
        description="event_time 不是 ISO-8601 UTC",
    )
    append_event(
        make_event(
            event_id="evt-invalid-dataset",
            dataset="twitter",
            operation="add",
            src=invalid_src,
            dst=invalid_dst,
            version=1,
            event_time=next_time(),
        ),
        fault_type="invalid_dataset",
        expected_status="invalid",
        category="invalid_endpoint_or_missing_field",
        description="dataset 不在允许的图数据集内",
    )
    append_event(
        make_event(
            event_id="evt-invalid-not-synthetic",
            dataset=dataset,
            operation="add",
            src=invalid_src,
            dst=invalid_dst,
            version=1,
            event_time=next_time(),
            is_synthetic=False,
        ),
        fault_type="invalid_synthetic_flag",
        expected_status="invalid",
        category="invalid_endpoint_or_missing_field",
        description="is_synthetic 不是 true",
    )

    return {
        "events": events,
        "records": metas,
        "coverage": {
            category: sorted(event_ids)
            for category, event_ids in sorted(coverage.items())
        },
        "total_events": len(events),
        "split_index": max(1, len(events) // 2),
    }
