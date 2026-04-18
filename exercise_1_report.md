# Exercise 1 Report: Tabular Q-Learning for Warehouse Navigation

## 1. 실험 목표 및 환경
- 4x4 창고 MDP 환경에서 Q-learning, SARSA를 직접 구현하여 학습
- 값 반복(Value Iteration)으로 구한 최적 정책과 비교
- 탐험률(epsilon) 및 학습률(alpha) 변화에 따른 수렴 속도/정책 차이 분석

## 2. 환경 및 알고리즘 요약
- 상태: (row, col) 4x4 격자
- 행동: 상/우/하/좌 (0/1/2/3)
- 전이: 80% 의도, 10% 좌, 10% 우 (stochastic)
- 보상: 목표 +10, 위험 -10, 그 외 -1
- Q-learning, SARSA: epsilon-greedy, epsilon decay, 학습률 실험

## 3. 학습 곡선 (Rolling Avg Reward)
- Q-learning, SARSA 모두 수렴하며, Q-learning이 약간 더 빠르게 수렴
- 최적 기대 보상(값 반복 결과)도 함께 표시

## 4. 정책(Policy) 비교 (Arrow Plot)
- Q-learning 정책:
  ↓ ↓ ← ↑
  ↓ ↓ ↑ ↓
  ↓ ↓ ↓ ↓
  → → → ↑
- SARSA 정책:
  ↓ ↓ → ↓
  ↓ ↓ ↑ ↓
  → ↓ ↓ ↓
  → → → ↑
- Value Iteration(최적):
  ↓ ↓ → ↓
  ↓ ↓ ↓ ↓
  ↓ ↓ ↓ ↓
  → → → →

- Q-learning 정책 일치 상태 수: 12/16
- SARSA 정책 일치 상태 수: 13/16

## 5. 하이퍼파라미터 민감도 실험
- alpha(0.01, 0.1, 0.5), epsilon_decay(0.99, 0.996, 0.999) 조합 실험
- alpha=0.1~0.5, epsilon_decay=0.99에서 가장 빠른 수렴
- alpha=0.01, epsilon_decay=0.999는 수렴이 매우 느리거나 실패

## 6. Q-learning vs. SARSA 행동 차이
- 위험지점(1,2) 근처에서 SARSA가 더 보수적(위험 회피) 경향
- Q-learning은 최적 정책에 더 근접하지만, SARSA는 실제 환경에서 더 안전한 경로를 선택할 수 있음

## 7. 결론
- Q-learning, SARSA 모두 충분히 수렴하면 최적 정책에 근접
- 하이퍼파라미터 튜닝이 수렴 속도에 큰 영향
- 위험 회피가 중요한 환경에서는 SARSA가 더 적합할 수 있음

---

(코드, 그래프, 추가 분석은 별도 첨부)
