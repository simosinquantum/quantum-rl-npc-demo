Quantum RL NPC: Real-Time Adaptive Decision-Making


Overview

This project benchmarks a Quantum Reinforcement Learning (QRL) agent built with PennyLane against a classical linear softmax policy agent in a real-time 2D obstacle-avoidance arena rendered with Pygame. Both agents start from random weights and learn online via Policy Gradient updates under identical reward rules.

Recorded Benchmark Result (30 Episodes)


Agent	Policy Type	Trainable Parameters	Goals Reached (Ep 1–30)
Quantum NPC (Cyan)
	2-qubit entangled PQC (PennyLane)	4	2 wins
Classical NPC (Orange)
	Softmax linear policy	8	0 wins

Recorded Benchmark Result (30 Episodes)Εξαγωγή στα Υπολογιστικά φύλλα

Environment & Reward Rules

• Arena: 500 × 500 2D space with start (80, 400), goal (400, 90) (goal radius 34 px), and a central obstacle (Rect(210, 220, 85, 28)).
• Episode limit: 110 steps per episode.
• Rewards: Normalized distance progress toward the target each step, +6.0 on reaching the goal, and -1.5 on colliding with the obstacle.
• Saved outputs: At Episode 30, the script exports assets/learning_curve.png and the trained parameters assets/quantum_weights.npy.

Quantum Circuit

Normalized relative coordinates (dx, dy) are encoded with RY rotations on 2 entangled qubits, producing probabilities over 4 discrete actions (UP, DOWN, LEFT, RIGHT):
Εμφάνιση κωδικού
Λήψη διαγράμματος SVG

Quick Start

bash
pip install pennylane pygame-ce numpy matplotlib
python quantum_npc_demo.py
Χρησιμοποιήστε τον κώδικα με προσοχή.

Author

Student-Athlete (Class of 2027) | 6'9" (2.07m) Forward/Center | Greece
Research interests: Quantum Computing, Reinforcement Learning, Virtual Reality, and Brain-Computer Interfaces.
• GitHub: [Your GitHub Profile URL]
• Email: [Your Email] | NCAA ID: [Your NCAA ID]
