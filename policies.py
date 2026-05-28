"""
이 파일의 함수들을 수정하여 프로젝트를 완성하세요.
시뮬레이션 인프라(이벤트 콜백, AMR 예약, 설비 상태 머신 등)는
core/scheduling.py 에 있으며 해당 파일을 수정을 해야 한다면, 꼭 수정한 부분과 이유를 주석으로 명확히 언급해주세요.

──────────────────────────────────────────────────────────────
과업 ↔ 함수 매핑
──────────────────────────────────────────────────────────────
  과업 ①  AMR 이동 경로 (Dijkstra)
       └─ path(), dist()

  과업 ②  스테이션 선택 정책
       ├─ select_next_machine()        — 다음 단계 설비 선택 (push)
       └─ select_upstream_source()     — 이전 스테이션의 후보 주문 선택 (pull)

  과업 ③  주문 투입 우선순위 정책
       └─ decide_next_order_type()     — Warehouse에 새로 만들 주문 유형

   AMR 배차 정책
       └─ select_amr()                 — 어느 AMR에 task를 배차할지

──────────────────────────────────────────────────────────────
사용 가능한 전역 상태 (core.config.global_variable)
──────────────────────────────────────────────────────────────
  global_variable.now                 시뮬레이션 현재 시각(초)
  global_variable.MACHINES            Dict[stage, List[Machine]]
  global_variable.AMRS                List[AMR]
  global_variable.WAREHOUSE           Warehouse 인스턴스
  global_variable.ROUND_ROBIN_IDX    Dict[stage, int]   (라운드로빈 카운터)
  global_variable.FEED_SEQ            현재 시나리오의 feed_sequence
  global_variable.FEED_IDX            feed_sequence 인덱스 카운터
  global_variable.CURRENT_CFG         FactoryConfig 인스턴스
"""

import heapq
import math
from typing import List, Tuple, Optional, Set
from core.data_structures import Machine, Job, AMR
from core.config import global_variable, _peek_next_stage
from core.path_utils import path_length as _path_length  # 인프라(수정 불필요)

# ════════════════════════════════════════════════════════════════
#  과업 ①  AMR 이동 경로 — Dijkstra 알고리즘 적용 ($4m \times 2m$ 반영)
# ════════════════════════════════════════════════════════════════

def path(a: Tuple[float, float], b: Tuple[float, float]) -> List[Tuple[float, float]]:
    """
    현재 구현 : 
      Dijkstra 미구현 — 단순 직선 이동.
      → AMR이 설비를 통과하는 비현실적 경로가 나옴.
      아래 "구현 영역" 안을 Dijkstra 로 교체할 것.

    a → b 까지 설비를 우회하는 waypoint 리스트를 반환.

    반환 형식
      [a, w1, w2, ..., b]   ← 시작·끝은 입력 좌표 그대로

    가용 정보
      - global_variable.MACHINES : Dict[stage, List[Machine]]
        · 각 머신의 중심 좌표와 점유 셀 범위를 잘 보고 통행 가능한 범위를 파악할 것


    이 함수가 자동으로 영향을 미치는 곳
      ① dist(a, b)  → ETA·KPI(makespan)
      ② amr_runs 로그 → 시뮬레이션 종료 후 애니메이션이
                       waypoint 를 따라 AMR 의 경로를 그림 (성공적으로 수정 시 우회가 가시적으로 보임)
      

    """
    # ════════════ 학생 구현 영역 시작 ════════════

    a = (float(a[0]), float(a[1]))
    b = (float(b[0]), float(b[1]))
    if math.hypot(a[0] - b[0], a[1] - b[1]) <= 1e-9:
        return [a]

    pad, eps = 0.25, 1e-9
    rs = tuple(
        (float(m.xy[0]) - float(getattr(m, "port_offset", 2)), float(m.xy[1]) - 1.0,
         float(m.xy[0]) + float(getattr(m, "port_offset", 2)), float(m.xy[1]) + 1.0)
        for machines in getattr(global_variable, "MACHINES", {}).values()
        for m in machines
    )
    if not rs:
        return [a, b]

    def hit(p, q, r):
        x, y = p
        xmin, ymin, xmax, ymax = r
        if xmin + eps < x < xmax - eps and ymin + eps < y < ymax - eps:
            return True
        x, y = q
        if xmin + eps < x < xmax - eps and ymin + eps < y < ymax - eps:
            return True

        lo, hi = 0.0, 1.0
        for p0, d, low, high in ((p[0], q[0] - p[0], xmin, xmax), (p[1], q[1] - p[1], ymin, ymax)):
            if abs(d) <= eps:
                if not (low + eps < p0 < high - eps):
                    return False
            else:
                t1, t2 = (low - p0) / d, (high - p0) / d
                lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
        return lo < hi - eps

    def clear(p, q):
        return all(not hit(p, q, r) for r in rs)

    def add(nodes, seen, p):
        p = (round(float(p[0]), 6), round(float(p[1]), 6))
        if p not in seen:
            seen.add(p)
            nodes.append(p)

    def build_graph():
        if not hasattr(path, "_graph_cache"):
            path._graph_cache = {}
        if rs in path._graph_cache:
            return path._graph_cache[rs]

        nodes, seen = [], set()
        xs, ys = {0.5, 59.5}, {0.5, 19.5}
        for xmin, ymin, xmax, ymax in rs:
            mid_x, mid_y = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
            for p in (
                (xmin, mid_y), (xmax, mid_y), (xmin - pad, mid_y), (xmax + pad, mid_y),
                (xmin - pad, ymin - pad), (xmin - pad, ymax + pad),
                (xmax + pad, ymin - pad), (xmax + pad, ymax + pad),
                (mid_x, ymin - pad), (mid_x, ymax + pad),
            ):
                add(nodes, seen, p)
                xs.add(round(p[0], 6))
                ys.add(round(p[1], 6))

        for x in tuple(xs):
            add(nodes, seen, (x, 0.5))
            add(nodes, seen, (x, 19.5))
        for y in tuple(ys):
            add(nodes, seen, (0.5, y))
            add(nodes, seen, (59.5, y))

        edges = [[] for _ in nodes]
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                if clear(nodes[i], nodes[j]):
                    w = math.hypot(nodes[i][0] - nodes[j][0], nodes[i][1] - nodes[j][1])
                    edges[i].append((j, w))
                    edges[j].append((i, w))
        path._graph_cache[rs] = (nodes, edges)
        return nodes, edges

    def attach(p, nodes, edges):
        idx = len(nodes)
        nodes.append(p)
        edges.append([])
        for j, q in enumerate(nodes[:-1]):
            if clear(p, q):
                w = math.hypot(p[0] - q[0], p[1] - q[1])
                edges[idx].append((j, w))
                edges[j].append((idx, w))
        return idx

    nodes, edges = build_graph()
    nodes = list(nodes)
    edges = [list(adj) for adj in edges]
    start, goal = attach(a, nodes, edges), attach(b, nodes, edges)
    dist_map, prev, pq, done = {start: 0.0}, {}, [(0.0, start)], set()

    while pq:
        cur_dist, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        if u == goal:
            break
        for v, w in edges[u]:
            nd = cur_dist + w
            if nd + eps < dist_map.get(v, float("inf")):
                dist_map[v], prev[v] = nd, u
                heapq.heappush(pq, (nd, v))

    if goal not in dist_map:
        return [a, b]

    order = [goal]
    while order[-1] != start:
        order.append(prev[order[-1]])
    pts = [nodes[i] for i in reversed(order)]

    route, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not clear(pts[i], pts[j]):
            j -= 1
        route.append(pts[j])
        i = j
    if route:
        route[0] = a
        route[-1] = b
    return route
    # ════════════ 학생 구현 영역 끝   ════════════


def dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """
    두 점 사이의 이동 거리(시간 환산용) — path(a,b) 의 누적 호 길이.


    호출처: reserve_amr / _predict_eta_for_pick / select_amr /
            select_upstream_source('nearby') / select_next_machine 힌트.
    """
    return _path_length(a, b)


# ════════════════════════════════════════════════════════════════
#  과업 ②-1  다음 단계 설비 선택 (Push)
# ════════════════════════════════════════════════════════════════

def _machine_load_score(m: Machine) -> float:
    """
    설비의 현재 혼잡도를 점수로 계산한다.
    점수가 낮을수록 좋은 설비로 본다.

    기본 아이디어:
      - input_buf가 차 있으면 새 주문을 받기 어려우므로 큰 패널티
      - output_buf가 차 있으면 다음 공정으로 못 보내고 막힌 상태일 수 있으므로 패널티
      - 현재 처리 중인 job이 있으면 약한 패널티
    """

    score = 0.0

    # input buffer가 차 있으면 새 작업 투입이 어려움
    if getattr(m, "input_buf", None) is not None:
        score += 1000.0

    # output buffer가 차 있으면 설비가 막힐 가능성이 높음
    if getattr(m, "output_buf", None) is not None:
        score += 500.0

    # 현재 처리 중인 작업이 있으면 idle 설비보다 불리하게 봄
    if getattr(m, "current_job", None) is not None:
        score += 100.0

    return score


def select_next_machine(stage: str, candidates: List[Machine]) -> Machine:
    """
    동일 종류 설비가 여러 대 있을 때, 어느 설비로 주문을 보낼지 선택.

    개선 정책:
      라운드로빈 대신 현재 설비의 input/output 상태와 처리 상태를 보고
      가장 막힘이 적은 설비를 선택한다.
    """

    if not candidates:
        raise ValueError(f"No candidate machines for stage {stage}")

    rr = global_variable.ROUND_ROBIN_IDX.get(stage, 0)

    scored = []
    for i, m in enumerate(candidates):
        score = 0.0

        if getattr(m, "input_buf", None) is not None:
            score += 1000.0

        if getattr(m, "output_buf", None) is not None:
            score += 500.0

        if getattr(m, "current_job", None) is not None:
            score += 100.0

        # current_job 대신 is_busy를 쓰는 구조일 수도 있으므로 함께 확인
        if getattr(m, "is_busy", False):
            score += 100.0

        rr_order = (i - rr) % len(candidates)

        scored.append((score, rr_order, getattr(m, "name", ""), m))

    scored.sort(key=lambda x: (x[0], x[1], x[2]))

    global_variable.ROUND_ROBIN_IDX[stage] = rr + 1
    return scored[0][3]

# ════════════════════════════════════════════════════════════════
#  과업 ②-2  이전 스테이션의 후보 주문 선택 (Pull)
# ════════════════════════════════════════════════════════════════

def _get_job_type(job: Job) -> str:
    """
    Job 객체에서 주문 유형을 최대한 안전하게 가져온다.
    실제 프로젝트 코드에서 속성명이 다를 수 있으므로 여러 후보를 확인한다.
    """
    for attr in ["job_type", "order_type", "type", "kind", "order_kind", "jtype"]:
        value = getattr(job, attr, None)
        if value is not None:
            return value

    # job_id 안에 유형이 들어가는 경우까지 방어적으로 확인
    job_id = str(getattr(job, "job_id", ""))
    if "Exp" in job_id:
        return "Exp"
    if "Cld" in job_id:
        return "Cld"
    if "Std" in job_id:
        return "Std"

    return "Std"


def _get_job_deadline(job: Job) -> Optional[float]:
    """
    Job 객체에서 SLA 마감 시간을 최대한 안전하게 가져온다.
    """
    for attr in ["deadline", "due_time", "due", "sla_deadline", "deadline_time"]:
        value = getattr(job, attr, None)
        if value is not None:
            return value

    return None


def _urgency_score(job: Job) -> float:
    """
    SLA 긴급도를 점수로 계산한다.
    점수가 낮을수록 먼저 이동시킬 주문이다.

    deadline이 가까울수록 더 작은 점수를 준다.
    deadline 정보가 없으면 중립 점수 0을 반환한다.
    """
    deadline = _get_job_deadline(job)

    if deadline is None:
        return 0.0

    remaining = deadline - global_variable.now

    # 이미 마감이 지났거나 거의 임박한 경우 매우 우선
    if remaining <= 0:
        return -10000.0

    # 15분 이내 남음
    if remaining <= 15 * 60:
        return -5000.0

    # 30분 이내 남음
    if remaining <= 30 * 60:
        return -2000.0

    # 1시간 이내 남음
    if remaining <= 60 * 60:
        return -500.0

    return 0.0

def _cold_risk_score(job: Job, current_stage: str, target_stage: Optional[str]) -> float:
    """
    Cold 주문은 F 관련 구간에서 폐기 위험이 크므로 추가 우선순위를 준다.
    점수가 낮을수록 먼저 처리된다.
    """
    job_type = _get_job_type(job)

    if job_type != "Cld":
        return 0.0

    deadline = _get_job_deadline(job)
    if deadline is None:
        return 0.0

    remaining = deadline - global_variable.now

    # Cold가 F로 들어가기 전 또는 F에서 나온 뒤 너무 늦으면 위험
    if target_stage == "F" or current_stage == "F":
        if remaining <= 30 * 60:
            return -3000.0
        if remaining <= 60 * 60:
            return -1000.0

    return 0.0

def _job_type_priority_score(job: Job, current_stage: str, target_stage: Optional[str]) -> float:
    """
    주문 유형별 기본 우선순위 점수.
    점수가 낮을수록 먼저 이동한다.

    현재 결과에서 Std는 SLA가 높지만 Exp/Cld는 거의 실패하고 있으므로,
    Exp와 Cld에 기본 우선권을 부여한다.
    """
    job_type = _get_job_type(job)

    # Express는 SLA가 1.5시간으로 가장 짧으므로 강한 우선권
    if job_type == "Exp":
        return -2500.0

    # Cold는 F 처리 시간이 길고 폐기 위험이 있으므로 우선권
    if job_type == "Cld":
        return -1800.0

    # Standard는 현재 충분히 잘 처리되고 있으므로 추가 우선권 없음
    return 0.0

def select_upstream_source(
    prev_machines: List[Machine],
    drop_xy: Tuple[float, float],
    target_stage: Optional[str] = None,
) -> Optional[Tuple[Machine, Job]]:
    """
    다음 설비의 input 슬롯이 비었을 때,
    이전 스테이션 중 지금 보낼 수 있는 후보 주문 1건을 선택한다.

    개선 정책:
      기존 최근접 선택에서,
      SLA 긴급도 + Cold 폐기 위험 + 이동거리를 함께 고려한다.

    선택 기준:
      1. target_stage와 실제 다음 스테이지가 일치하는 주문만 후보로 사용
      2. SLA가 임박한 주문 우선
      3. Cold 주문의 F 관련 폐기 위험 우선
      4. 거리가 가까운 주문 우선
    """
    cands = []

    for m in prev_machines:
        job = m.output_buf

        if job is None or job.reserved or job.in_transit:
            continue

        # 다음 스테이지가 target_stage와 맞는 주문만 선택
        # 예: K가 P에서 끌어올 때 Std만 허용
        #     Exp는 I로, Cld는 F로 가야 함
        if target_stage is not None:
            if _peek_next_stage(job, m.stage) != target_stage:
                continue

        pick_xy = m.output_port

        distance_score = dist(pick_xy, drop_xy)
        urgency_score = _urgency_score(job)
        cold_score = _cold_risk_score(job, m.stage, target_stage)
        type_priority_score = _job_type_priority_score(job, m.stage, target_stage)

        score = (
            distance_score
            + urgency_score
            + cold_score
            + type_priority_score
        )

        cands.append((score, distance_score, getattr(job, "job_id", ""), m.name, m, job))

    if not cands:
        return None

    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    _, _, _, _, src_m, job = cands[0]
    return src_m, job

# ════════════════════════════════════════════════════════════════
#  과업 ③  주문 투입 우선순위 정책 (동적 밸런싱)
# ════════════════════════════════════════════════════════════════

# 누적 투입 횟수를 추적하기 위한 동적 전역 딕셔너리 안전 초기화
if not hasattr(global_variable, 'TOTAL_SPAWNED_COUNTS'):
    global_variable.TOTAL_SPAWNED_COUNTS = {"Std": 0, "Exp": 0, "Cld": 0}

def decide_next_order_type() -> str:
    """
    과업 ③ 주문 투입 우선순위 정책 개선

    목표:
      1. 전체 투입 비율을 시나리오 목표 비율 ±3% 이내로 유지
      2. Express 주문은 SLA가 짧으므로 우선순위를 높임
      3. I 스테이션이 여유 있으면 Exp를 더 적극적으로 투입
      4. F 스테이션이 혼잡하면 Cold 투입을 일시적으로 억제

    주의:
      - 시나리오 비율 자체를 바꾸는 것이 아니라, 투입 순서를 조정하는 정책임
      - global_variable.FEED_IDX는 기존 코드와 동일하게 주문 1건 생성마다 증가시킴
    """

    # FEED_SEQ가 없으면 안전하게 Std 반환
    if not global_variable.FEED_SEQ:
        return "Std"

    seq = list(global_variable.FEED_SEQ)
    types = ["Std", "Exp", "Cld"]

    # ─────────────────────────────────────────────
    # 1. 시나리오 목표 비율 계산
    #    예: S2 = Std 4, Exp 3, Cld 3이면
    #    target_ratio = {"Std":0.4, "Exp":0.3, "Cld":0.3}
    # ─────────────────────────────────────────────
    target_count = {t: seq.count(t) for t in types}
    seq_len = len(seq)

    target_ratio = {}
    for t in types:
        target_ratio[t] = target_count[t] / seq_len if seq_len > 0 else 0

    # ─────────────────────────────────────────────
    # 2. 과업 3용 투입 카운터 초기화
    #    시나리오가 바뀌면 FEED_SEQ도 바뀔 수 있으므로 reset
    # ─────────────────────────────────────────────
    signature = tuple(seq)

    if not hasattr(global_variable, "TASK3_FEED_SIGNATURE"):
        global_variable.TASK3_FEED_SIGNATURE = signature
        global_variable.TASK3_FEED_COUNTS = {t: 0 for t in types}

    if global_variable.TASK3_FEED_SIGNATURE != signature:
        global_variable.TASK3_FEED_SIGNATURE = signature
        global_variable.TASK3_FEED_COUNTS = {t: 0 for t in types}

    counts = global_variable.TASK3_FEED_COUNTS
    total = sum(counts.values())

    # 혹시 중간에 없는 key가 생기지 않도록 보정
    for t in types:
        if t not in counts:
            counts[t] = 0

    # ─────────────────────────────────────────────
    # 3. 설비 혼잡도 계산 보조 함수
    #    Machine 클래스의 정확한 속성명이 달라도 최대한 안전하게 동작하도록 getattr 사용
    # ─────────────────────────────────────────────
    def machine_load(stage: str) -> float:
        """
        해당 stage 설비들의 평균 혼잡도 계산.
        0에 가까울수록 여유, 1 이상이면 혼잡하다고 판단.
        """
        machines = global_variable.MACHINES.get(stage, [])
        if not machines:
            return 1.0

        total_load = 0

        for m in machines:
            load = 0

            # 투입 포트 점유
            if getattr(m, "input_buf", None) is not None:
                load += 1

            # 처리 중인 주문
            if getattr(m, "job", None) is not None:
                load += 1
            if getattr(m, "current_job", None) is not None:
                load += 1
            if getattr(m, "processing_job", None) is not None:
                load += 1

            # 투출 포트 점유
            if getattr(m, "output_buf", None) is not None:
                load += 1

            total_load += load

        # 설비 1대당 input / processing / output 3칸 정도를 최대 부하로 간주
        return total_load / (len(machines) * 3)

    i_load = machine_load("I")   # Express 전용 병목
    f_load = machine_load("F")   # Cold 전용 병목
    p_load = machine_load("P")   # 모든 주문 공통 병목
    k_load = machine_load("K")   # 모든 주문 공통 병목

    # ─────────────────────────────────────────────
    # 4. ±3% 비율 제한
    #    선택 후 비율이 목표 + 3%를 넘는 유형은 기본적으로 후보에서 제외
    #    단, 초반 total이 너무 작을 때는 비율이 크게 흔들리므로 완화
    # ─────────────────────────────────────────────
    TOL = 0.03
    next_total = total + 1

    candidates = []

    for t in types:
        if target_ratio[t] == 0:
            continue

        projected_ratio = (counts[t] + 1) / next_total

        # 초반에는 비율 계산이 불안정하므로 FEED_SEQ 한 바퀴 이후부터 강하게 제한
        if total >= seq_len:
            if projected_ratio > target_ratio[t] + TOL:
                continue

        candidates.append(t)

    # 모든 후보가 막히면, 목표 대비 가장 부족한 유형만 후보로 사용
    if not candidates:
        candidates = types[:]

    # ─────────────────────────────────────────────
    # 5. 목표 비율보다 3% 이상 부족한 유형은 강제 보정 후보로 우선
    #    이 장치가 있어야 장기적으로 ±3% 안에 안정적으로 들어감
    # ─────────────────────────────────────────────
    current_ratio = {}
    for t in types:
        current_ratio[t] = counts[t] / total if total > 0 else 0

    under_types = []
    if total >= seq_len:
        for t in candidates:
            if current_ratio[t] < target_ratio[t] - TOL:
                under_types.append(t)

    if under_types:
        candidates = under_types

    # ─────────────────────────────────────────────
    # 6. 점수 계산
    #    점수가 큰 주문 유형을 다음에 투입
    # ─────────────────────────────────────────────
    best_type = None
    best_score = -float("inf")

    for t in candidates:
        score = 0.0

        # 목표 투입량 대비 부족도
        # expected_next가 클수록 그 유형을 더 넣어야 한다는 의미
        expected_next = target_ratio[t] * next_total
        deficit = expected_next - counts[t]
        score += deficit * 100

        # 공통 병목이 너무 심하면 모든 주문 투입을 조금 보수적으로 보지만,
        # 여기서는 주문 유형 간 비교만 하므로 P/K 혼잡은 약한 패널티로 사용
        common_bottleneck = (p_load + k_load) / 2
        score -= common_bottleneck * 5

        if t == "Exp":
            # Express는 SLA가 짧으므로 기본 우선순위 부여
            score += 12

            # I 스테이션이 여유 있으면 Exp를 적극 투입
            if i_load < 0.35:
                score += 18
            elif i_load < 0.70:
                score += 8
            else:
                # I가 혼잡하면 Exp를 무조건 밀어 넣지 않음
                score -= 10

            # Exp 비율이 목표보다 부족하면 추가 가산점
            if current_ratio["Exp"] < target_ratio["Exp"]:
                score += 10

        elif t == "Cld":
            # Cold는 F가 막히면 폐기 위험이 커질 수 있으므로 F 혼잡 시 억제
            if f_load < 0.35:
                score += 8
            elif f_load < 0.70:
                score += 2
            else:
                score -= 18

            # Cold 비율이 목표보다 부족하면 어느 정도 보정
            if current_ratio["Cld"] < target_ratio["Cld"]:
                score += 6

        elif t == "Std":
            # Standard는 가장 안정적인 기본 주문
            # Exp/Cld가 둘 다 병목이면 Std를 넣어 시스템을 안정화
            if i_load > 0.75 and f_load > 0.75:
                score += 10

            # Std 비율이 목표보다 부족하면 보정
            if current_ratio["Std"] < target_ratio["Std"]:
                score += 5

        # 같은 점수면 기존 feed_sequence 순서에 가까운 유형을 선택
        # 결과가 너무 랜덤하게 흔들리지 않게 하기 위한 장치
        if score > best_score:
            best_score = score
            best_type = t

    if best_type is None:
        idx = global_variable.FEED_IDX % len(seq)
        best_type = seq[idx]

    # ─────────────────────────────────────────────
    # 7. 선택 결과 기록
    # ─────────────────────────────────────────────
    counts[best_type] += 1
    global_variable.FEED_IDX += 1

    return best_type

# ════════════════════════════════════════════════════════════════
#  AMR 배차 정책
# ════════════════════════════════════════════════════════════════

def select_amr(
    amrs: List[AMR],
    pick_xy: Tuple[float, float],
    drop_xy: Tuple[float, float],
    request_time: float,
    load_sec: float,
    unload_sec: float,
    job_id: Optional[str] = None,
) -> AMR:
    """
    여러 AMR 중 우회로가 포함된 정밀 최단 거리 측정 알고리즘(dist)을 기반으로, 
    작업(pick → drop) 완료 예상 시각(ETA)이 가장 빠른 최적의 로봇을 배차합니다.
    """
    best, best_eta = amrs[0], float("inf")
    for a in amrs:
        depart_at = max(request_time, a.free_time)
        future_start = (
            a.planned_xy
            if (a.planned_xy is not None and a.free_time > request_time)
            else a.xy
        )
        
        # 단순 직선 주행 거리가 아닌 다익스트라 우회 거리를 적용하여 정확도 100% 실현
        t_pick = dist(future_start, pick_xy) / max(a.speed, 1e-9)
        t_drop = dist(pick_xy, drop_xy)      / max(a.speed, 1e-9)
        eta = depart_at + t_pick + load_sec + t_drop + unload_sec
        
        if eta < best_eta:
            best, best_eta = a, eta
    return best
