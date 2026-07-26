# AI Snake Game Design Using Reinforcement Learning

A Deep Q-Learning (DQN) implementation of the classic Snake Game using **PyTorch**, **Pygame**, and **Matplotlib**.

---

## 🧠 Project Architecture

The system consists of four main components:

1. **`game.py`**: Custom Pygame environment for the Snake Game providing state observations, rewards, and action step updates.
2. **`model.py`**: Neural Network (`Linear_QNet`) architecture with 11 input states, 256 hidden neurons, and 3 action output Q-values. Uses Adam Optimizer and MSE Loss with Bellman Equation updates.
3. **`agent.py`**: Deep Q-Learning Agent handling state calculation, Epsilon-Greedy exploration/exploitation, and Replay Memory.
4. **`helper.py`**: Real-time score analytics and training progress visualizer.

---

## 📊 State Representation (11 Variables)

The agent perceives the environment through an 11-element binary state vector:

- **Danger Straight** (1 if collision straight ahead, 0 otherwise)
- **Danger Right** (1 if collision to the right, 0 otherwise)
- **Danger Left** (1 if collision to the left, 0 otherwise)
- **Direction Left**
- **Direction Right**
- **Direction Up**
- **Direction Down**
- **Food Left**
- **Food Right**
- **Food Up**
- **Food Down**

---

## 🎯 Action Space (3 Actions)

- `[1, 0, 0]`: Continue Straight
- `[0, 1, 0]`: Turn Right
- `[0, 0, 1]`: Turn Left

---

## 🏆 Reward Policy

- **+10**: Eating Food
- **-10**: Collision / Game Over
- **0**: Normal Movement Step

---

## 🚀 How to Run

Activate the environment and start training:

```bash
python agent.py
```
