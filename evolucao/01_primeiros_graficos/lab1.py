import numpy as np
import matplotlib.pyplot as plt

def codigo1():
    x = np.array([1, 2, 3, 4, 5])

    y = np.array([2, 4, 6, 8, 10])

    print(f"x_train = {x}")
    print(f"y_train = {y}")

    #MONTAR GRAFICO (COMANDO RAIZ)
    plt.scatter(x, y, marker='x', c='r')
    #titlulo
    plt.title("Housing Prices")
    #titulo eixo x
    plt.xlabel('x')
    #titulo eixo y
    plt.ylabel('y')
    #mostrar grafico
    plt.show()

def codigo2():

    pontos_x = [1, 2, 3, 4, 5]
    pontos_y = [5, 10, 15, 20, 25]

    x = np.array(pontos_x)
    y = np.array(pontos_y)

    print(f"x = {x}")
    print(f"y = {y}")

    plt.scatter(x, y, marker='x', c='g')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title("Pontos informados")
    plt.show()


if __name__ == "__main__":
    codigo2()