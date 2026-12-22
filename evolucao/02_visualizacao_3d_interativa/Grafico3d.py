import numpy as np
import matplotlib.pyplot as plt


x_train = np.array([1.0, 1.7, 2.0, 2.5, 3.0, 3.2])
y_train = np.array([250, 300, 480, 430, 630, 730])


def compute_cost(x, y, w, b):
    m = x.shape[0]  
    cost_sum = 0
    for i in range(m):
        f_wb = w * x[i] + b
        cost = (f_wb - y[i]) ** 2
        cost_sum += cost
    total_cost = (1 / (2 * m)) * cost_sum
    return total_cost


def plot_data_and_fit(x, y, w, b):
    plt.scatter(x, y, marker="x", c="r", label="Dados reais")
    plt.plot(x, w * x + b, c="b", label=f"Modelo (w={w}, b={b})")
    plt.title("Preço das casas")
    plt.xlabel("Tamanho (1000 sqft)")
    plt.ylabel("Preço (1000s de dólares)")
    plt.legend()


def soup_bowl(x, y):
    """Gráfico 3D do custo J(w, b) em formato de 'tigela'."""
    w_vals = np.linspace(-100, 500, 60)
    b_vals = np.linspace(-200, 300, 60)
    W, B = np.meshgrid(w_vals, b_vals)
    J = np.zeros_like(W)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            J[i, j] = compute_cost(x, y, W[i, j], B[i, j])

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(W, B, J, cmap="viridis", alpha=0.85)
    ax.set_xlabel("w")
    ax.set_ylabel("b")
    ax.set_zlabel("Custo J(w, b)")
    ax.set_title("Soup bowl: função de custo")

#modelo interativo de shelby
def interactive_cost(x, y):
    w_vals = np.linspace(-100, 500, 100)
    b_vals = np.linspace(-200, 300, 100)
    W, B = np.meshgrid(w_vals, b_vals)
    J = np.array([[compute_cost(x, y, w, b) for w in w_vals] for b in b_vals])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax2.contour(W, B, J, levels=30, cmap="viridis")
    ax2.set_xlabel("w")
    ax2.set_ylabel("b")
    ax2.set_title("Contorno do custo (clique aqui)")

    ax1.scatter(x, y, marker="x", c="r")
    ax1.set_xlabel("Tamanho (1000 sqft)")
    ax1.set_ylabel("Preço (1000s de dólares)")
    ax1.set_title("Dados e reta do modelo")
    (line,) = ax1.plot(x, 200 * x + 100, c="b")
    ax1.set_ylim(0, 900)

    #momento do claude
    def onclick(event):
        if event.inaxes != ax2 or event.xdata is None or event.ydata is None:
            return
        w, b = event.xdata, event.ydata
        line.set_ydata(w * x + b)
        ax1.set_title(f"w={w:.0f}, b={b:.0f}, custo={compute_cost(x, y, w, b):.0f}")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", onclick)
    #calado claude


if __name__ == "__main__":
    plt.close("all")
    plot_data_and_fit(x_train, y_train, w=200, b=100)
    plt.show()

    soup_bowl(x_train, y_train)
    plt.show()

    interactive_cost(x_train, y_train)
    plt.show()