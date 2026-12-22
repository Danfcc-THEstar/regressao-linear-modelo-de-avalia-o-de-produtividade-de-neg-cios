import numpy as np
import time
import matplotlib.pyplot as plt

try:
    def linear_regrecion(x, w, b):
        return w * x + b

    def custo(x, w , b, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        m = x.shape[0]
        if m == 0:
            raise ValueError("x e y não podem estar vazios")
        if m != y.shape[0]:
            raise ValueError("x e y precisam ter a mesma quantidade de valores")
        custo_total = 0.0

        with np.errstate(over="ignore", invalid="ignore"):
            for i in range(m):
                fwb = linear_regrecion(x[i], w, b)       # fwb é iqual ao eixo x do grafico.
                custo_total += (fwb - y[i]) ** 2
        
        
        return custo_total/ (2 * m)

    def gradiente_descendente(x, y, w_peso, b, alpha):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        m = x.shape[0]
        if m == 0:
            raise ValueError("x e y não podem estar vazios")
        if m != y.shape[0]:
            raise ValueError("x e y precisam ter a mesma quantidade de valores")
        dj_dw = 0.0
        dj_db = 0.0

        with np.errstate(over="ignore", invalid="ignore"):
            for  j in range(m):
                fwb  = linear_regrecion(x[j], w_peso, b)

                dj_dw += (fwb - y[j]) * x[j]
                dj_db += (fwb - y[j])

            dj_dw /= m                            # média
            dj_db /= m

            w_peso = w_peso - alpha * dj_dw
            b = b - alpha * dj_db

        return w_peso, b


    def main():
        x_train = np.array([float(v) for v in input("Digite os valores de x (ex: tamanho): ").split()])
        y_train = np.array([float(v) for v in input("Digite os valores de y (ex: preço): ").split()])


        if x_train.shape[0] == 0 or y_train.shape[0] == 0:
                raise ValueError("x e y não podem estar vazios")
        
        if x_train.shape[0] != y_train.shape[0]:
                raise ValueError("x e y precisam ter a mesma quantidade de valores")

        if not np.all(np.isfinite(x_train)) or not np.all(np.isfinite(y_train)):
                raise ValueError("x e y devem conter apenas números finitos (sem nan ou inf)")

        w_peso = 0.0
        b = 0.0
        max_alpha = 1.0 / (np.mean(x_train ** 2) + 1.0)
        alpha = min(0.00271, max_alpha)
        m_interact = 1000
        historico = []

        for _ in range(m_interact):
            w_peso, b = gradiente_descendente(x_train, y_train, w_peso, b, alpha)
            custo_atual = custo(x_train, w_peso, b, y_train)
            if not np.isfinite(custo_atual) or not np.isfinite(w_peso) or not np.isfinite(b):
                raise ValueError("Os valores geraram overflow numérico; tente valores menores de x ou y")
            historico.append(custo_atual)

        print(f"w = {w_peso:.4f}, b = {b:.4f}")

        plt.plot(historico)

        plt.xlabel('Iterações')
        plt.ylabel('Custo')
        plt.title('Custo ao longo das iterações')
        plt.show()
        plt.figure()

        plt.scatter(x_train, y_train, label="Dados")
        plt.plot(x_train, w_peso * x_train + b, color="red", label="Reta aprendida")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend()
        plt.show()
        

    def mensagem():
        while True:
                x_texto = input("Digite os valores de x (ex: tamanho): ")
                y_texto = input("Digite os valores de y (ex: preço): ")
                for sep in (",", "/", ";", ":"):
                    x_texto = x_texto.replace(sep, " ")
                    y_texto = y_texto.replace(sep, " ")
                x_train = np.array([float(v) for v in x_texto.split()])
                y_train = np.array([float(v) for v in y_texto.split()])
                if x_train.shape[0] == 0 or y_train.shape[0] == 0:
                            raise ValueError("x e y não podem estar vazios")
                if x_train.shape[0] != y_train.shape[0]:
                            raise ValueError("x e y precisam ter a mesma quantidade de valores")
                if not np.all(np.isfinite(x_train)) or not np.all(np.isfinite(y_train)):
                            raise ValueError("x e y devem conter apenas números finitos (sem nan ou inf)")
                return x_train, y_train
                

    if __name__ == "__main__":
        while True:
            try:
                main()
                break
            except ValueError as e:
                print(f"Erro: {e}")
                for i in range(1, 6):
                    print("Falha no programa, tentando abrir novamente" + "." * i)
                    time.sleep(1.5)
                print("(Pressione Ctrl+C para sair)\n")
            except (KeyboardInterrupt, EOFError):
                print("\nPrograma encerrado pelo usuário.")
                break

except ValueError as e:
    print(f"Erro: {e}")
        

     
     