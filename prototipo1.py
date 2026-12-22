import numpy as np
import time
import matplotlib.pyplot as plt
if __name__ == "__main__":
    try:

        time.sleep(1)
        print("=" * 80)
        print("\n\n[[[[[Bem-vindo ao programa de regressão linear!]]]]]\n")
        time.sleep(2.5)
        print("A IA serve para estimar um valor de negócio a partir de uma quantidade.\n Por exemplo, dado quantas unidades foram vendidas e o faturamento de cada venda,\nela aprende uma reta que prevê o valor\n\n")

    except TypeError as error:

        for i in range (1, 4):
            print("-----------------[[verifique se sua máquina local está com problema]]------------------\n\n")
            time.sleep(3)
            print("ERRO NO SISTEMA" + "." * i)
        
if True:  ## começa o codigo (correção do shelbão kkkk)
    def linear_regrecion(x, w, b):   
                                                            #$ fwb = w * x + b (shelby)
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
                fwb = linear_regrecion(x[i], w, b)       # fwb é iqual ao eixo x do grafico.(shelvy)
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

            dj_dw /= m                            #derivada do shelby, média.
            dj_db /= m

            w_peso = w_peso - alpha * dj_dw
            b = b - alpha * dj_db

        return w_peso, b

                                                        #modelo 3d exeplo (feito pelo claude)
    def soup_bowl(x, y, w_peso, b):                          # [3D] função nova, igual à sua
        """Gráfico 3D do custo J(w, b) em formato de 'tigela'."""
        amp_w = max(abs(w_peso), 1) * 2                      # [3D] faixa centrada no w aprendido
        amp_b = max(abs(b), 1) * 2                           # [3D] faixa centrada no b aprendido
        w_vals = np.linspace(w_peso - amp_w, w_peso + amp_w, 60)
        b_vals = np.linspace(b - amp_b, b + amp_b, 60)
        W, B = np.meshgrid(w_vals, b_vals)
        J = np.zeros_like(W)
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                J[i, j] = custo(x, W[i, j], B[i, j], y)      # [3D] usa a sua função custo() (claude)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(W, B, J, cmap="viridis", alpha=0.85)
        ax.set_xlabel("w")
        ax.set_ylabel("b")
        ax.set_zlabel("Custo J(w, b)")
        ax.set_title("Soup bowl: função de custo feita pela IA de shelby")



# [ADICIONADO] função nova com os 4 gráficos na mesma tela (gemini, e revisado por el-shelbyto)
    def mostrar_graficos(x_train, y_train, w_peso, b, historico, hist_w, hist_b):


        fig = plt.figure(figsize=(12, 8))

        # 1) Custo ao longo das iterações, 0 a esquerda..., mas ok
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(historico)
        ax1.set_xlabel('Iterações')
        ax1.set_ylabel('Taxa de ERRO de aprendizado')
        ax1.set_title('CUSTO ao longo das iterações')

        # 2) Reta aprendida, ok 
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.scatter(x_train, y_train, label="DaTA base da IA:")
        ax2.plot(x_train, w_peso * x_train + b, color="red", label="Reta aprendida")
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.legend()
        ax2.set_title('Regressão linear')

        # Cálculos da tigela (usados no 3 e no 4), faltou organização, mas tá funcionado (não faria assim), ok
        amp_w = max(abs(w_peso), 1) * 2
        amp_b = max(abs(b), 1) * 2
        w_vals = np.linspace(w_peso - amp_w, w_peso + amp_w, 60)
        b_vals = np.linspace(b - amp_b, b + amp_b, 60)
        W, B = np.meshgrid(w_vals, b_vals)
        J = np.zeros_like(W)
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                J[i, j] = custo(x_train, W[i, j], B[i, j], y_train)

        # 3) Soup bowl 3D  , ok
        ax3 = fig.add_subplot(2, 2, 3, projection="3d")
        ax3.plot_surface(W, B, J, cmap="viridis", alpha=0.85)
        ax3.set_xlabel("w")
        ax3.set_ylabel("b")
        ax3.set_zlabel("Custo J(w, b)")
        ax3.set_title("Soup bowl 3D")

        # 4) Tigela vista de cima + caminho da derivada , troquei as cores, quero mais bonito
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.contour(W, B, J, levels=25, cmap="viridis")
        ax4.plot(hist_w, hist_b, color="blue", linewidth=2, label="derivada da curva")
        ax4.scatter(hist_w[0], hist_b[0], color="orange", label="Início (0, 0)")
        ax4.scatter(w_peso, b, color="blue", marker="x", s=80, label="O meu resultado FINAL")
        ax4.set_xlabel("w")
        ax4.set_ylabel("b")
        ax4.set_title("Tigela vista de cima (contorno)")  #gostei gemini
        ax4.legend()

        plt.tight_layout()
        plt.show()            #dale

 

    def escolher_modelo():      ## usei o claude como escra... ou quero dizer, estagiario.
        while True:
            opcao = input("Escolha o modelo do seu negocio (1 a 7): ")

            if opcao == "1":
                print("\nVoce escolheu o modelo 1 (até 10)")

                return 1
            elif opcao == "2":
                print("\nVoce escolheu o modelo 2 (até 100)")
                return 2
            elif opcao == "3":
                print("\nVoce escolheu o modelo 3 (até 1000)")
                return 3
            elif opcao == "4":
                print("\nVoce escolheu o modelo 4 (até 10000)")
                return 4   #claude foi meio trouxa kk, gostei.
            elif opcao == "5":
                print("\nVoce escolheu o modelo 5 (até 100000)")
                return 5
            elif opcao == "6":
                print("\nVoce escolheu o modelo 6 (até 1000000)")
                return 6
            elif opcao == "7":
                print("\nVoce escolheu o modelo 7 (até 10000000)")
                return 7
            else:
                print("\nOpção errada, tenta de novo!\n\n")
                #(shelby)

    def main():
        for i in range(1, 8):
            print(str(i) + ") quantidade/tamanho até " + str(10 ** i))

        time.sleep(0.7)                        
        escolha = int(input("--~~--> Escolha a ESCALA do seu negocio (1 a 7 como modelo de maior numero): "))
        if escolha < 1 or escolha > 7:
            raise ValueError("\n----modelo inválido ou não existe----\n")
        #modelos de ia:
        model = 10 ** escolha
        alpha = 1 / (model ** 2 + 1)
        LIMITE_X = (2 / alpha - 1) ** 0.5

        time.sleep(1.5)
        print("-" * 40)
        print(f"\nModelo de negocio decidido ~~> [[eixo x: {model}, alpha = {alpha:.10f}]]")


        time.sleep(0.5)
        x_train = np.array([float(v) for v in input("Digite os valores de X (ex: ): ").split()])
        y_train = np.array([float(v) for v in input("Digite os valores de Y (ex: preço): ").split()])


        if x_train.shape[0] == 0 or y_train.shape[0] == 0:
                raise ValueError("x e y não podem estar vazios")

        if x_train.shape[0] != y_train.shape[0]:
                raise ValueError("x e y precisam ter a mesma quantidade de valores")

        if not np.all(np.isfinite(x_train)) or not np.all(np.isfinite(y_train)):
                raise ValueError("x e y devem conter apenas números finitos (sem nan ou inf)")

        if np.abs(x_train).max() > LIMITE_X:      #modular alpha (shelby) para evitar overflow na função custo
            print(f"Aviso: os valores de x devem ser no máximo {LIMITE_X:.0f}")
            raise ValueError("x acima do limite")

        
        else:
            time.sleep(1.5)  # pausa para ler (shelby)
            print("Valores de x e y aceitos! maquina aprendendo.")
            if np.abs(x_train).max() < model / 100:
                print("Dica: para valores de x pequenos assim, escolha uma escala menor para aprender melhor.")

        w_peso = 0.0
        b = 0.0
        m_interact = 1000
        historico = []
        hist_w = [w_peso]
        hist_b = [b]


        for _ in range(m_interact):
            w_peso, b = gradiente_descendente(x_train, y_train, w_peso, b, alpha)
            custo_atual = custo(x_train, w_peso, b, y_train)
            if not np.isfinite(custo_atual) or not np.isfinite(w_peso) or not np.isfinite(b):
                raise ValueError("Os valores geraram overflow numérico; tente valores menores de x ou y")
            historico.append(custo_atual)
            hist_w.append(w_peso)    # [ADICIONADO]
            hist_b.append(b)         # [ADICIONADO]

        time.sleep(0.5)
        print(f"\nw = {w_peso:.4f}, b = {b:.4f}\n\n")

        mostrar_graficos(x_train, y_train, w_peso, b, historico, hist_w, hist_b)    #add by shelby, gemini, esqueceu foi??


        #créditos
        print("=" * 55)
        print("=" * 55)

        
        print("\n/[[[CREATOR: Daniel Francisco Carneiro Cacvalcanti, (o famoso shelby)]]]/\n")
        print("~~~> github name: Dafcc_THEstar\n")

        
        print("=" * 55)
        print("=" * 55)
        print("\n\n")   #fim do progama
                                      


    if __name__ == "__main__":                      ## correção do claude
        while True:                                          # [CORREÇÃO] precisa de um loop para reabrir
            try:
                main()
                break                                        # [CORREÇÃO] se deu certo, sai do loop
            except ValueError as e:
                print(f"\nErro: {e}")
                for i in range(1, 8):
                    print("====" * 10)
                    print("Falha no programa, tentando abrir novamente." + ".." * i)
                    time.sleep(1)
                
                print("====" * 10 + "\n(Pressione Ctrl+C para sair)\n")
            except (KeyboardInterrupt, EOFError):
                print("\nPrograma encerrado pelo usuário.")
                break
                    
                    #trava de segurança!!!