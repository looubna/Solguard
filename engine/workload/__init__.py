"""SOLGUARD Agent 1, Workload & Activity: recognises what each worker is doing from site cameras (optionally a wrist IMU)
and estimates their physical workload with its uncertainty, for the central heat-risk engine.

Modules: video (read), perceive (detect, track, pose), geometry (camera -> site metres), features, activity
(classifier + bouts), workload (rules), effort (M, W), imu (wrist branch, identity binding), contract (output
message), agent (the chain), study (benchmarks). Design and evidence: docs/agents/agent1-workload.md.
"""
ACTIVITIES = ['idle', 'walk', 'carry', 'lift_lower', 'dig_shovel', 'floor_work', 'overhead_work', 'climb', 'push_pull',
              'hand_tool', 'operate_machine']
VERSION = '0.1.0'
