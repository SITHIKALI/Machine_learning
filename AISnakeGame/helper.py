import matplotlib.pyplot as plt

plt.ion()


def plot(scores, mean_scores):
    plt.clf()
    plt.title('Training Progress - Reinforcement Learning Snake AI')
    plt.xlabel('Number of Games')
    plt.ylabel('Score')
    plt.plot(scores, label='Score', color='blue')
    plt.plot(mean_scores, label='Mean Score', color='orange')
    plt.ylim(ymin=0)
    plt.text(len(scores) - 1, scores[-1], str(scores[-1]))
    if len(mean_scores) > 0:
        plt.text(len(mean_scores) - 1, mean_scores[-1], f"{mean_scores[-1]:.2f}")
    plt.legend(loc='upper left')
    plt.show(block=False)
    plt.pause(0.1)
