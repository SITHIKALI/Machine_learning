import torch
import os
from game import SnakeGameAI
from model import Linear_QNet
from agent import Agent

SPEED = 20  # Display speed for watching AI play


def watch_ai():
    game = SnakeGameAI()
    agent = Agent()

    model_path = os.path.join(os.path.dirname(__file__), 'model', 'model.pth')
    if os.path.exists(model_path):
        agent.model.load_state_dict(torch.load(model_path))
        agent.model.eval()
        print(f"Loaded trained AI model from: {model_path}")
    else:
        print("No trained model checkpoint found. AI will play using random / initial model weights.")

    game.clock.tick(SPEED)
    print("Watching Trained AI Agent Play Snake Game...")

    while True:
        state = agent.get_state(game)
        state_tensor = torch.tensor(state, dtype=torch.float)
        prediction = agent.model(state_tensor)
        move_idx = torch.argmax(prediction).item()
        
        final_move = [0, 0, 0]
        final_move[move_idx] = 1

        reward, done, score = game.play_step(final_move)

        if done:
            print(f"Game Finished | AI Final Score: {score}")
            game.reset()


if __name__ == '__main__':
    watch_ai()
