import matplotlib.pyplot as plt

def plot_results(y_true, y_pred):
    plt.figure()
    plt.plot(y_true.values, label="Actual")
    plt.plot(y_pred, label="Predicted")
    plt.legend()
    plt.title("Energy Consumption Forecast")
    plt.savefig("outputs/result.png")
    plt.show()