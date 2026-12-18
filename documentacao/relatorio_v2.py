"""Second version of the case 02 report, aligned with the presentation (December 2026).

Differences from relatorio_final.py: presentation naming (P-todas, T1 to T4, p×t, M0 to M3),
confidence intervals for every time contrast, the definition of the training loop and the
final challenger design (two training scenarios, one common test, Optuna for every LightGBM).
Reads only files published in estudo/*/resultados (see consolidar_cenarios.py) and writes
entrega/relatorio_v2.pdf; the first report is left untouched.

At the root: ./ativar.sh -B documentacao/relatorio_v2.py
"""
import json
from io import BytesIO
from pathlib import Path

from relatorio_final import (A, CINZA, L, LINHA, M, MARINHO, U, VERDE, Relatorio, fmt, treinos)

RAIZ = Path(__file__).resolve().parents[1]
EST = RAIZ / "estudo"
DESTINO = RAIZ / "entrega/relatorio_v2.pdf"
PAGINAS = 6
NOMES = {"gru": "M0  GRU", "dock12": "M1  12 atributos", "completo": "M2  completo", "boruta": "M3  Boruta"}


def ler(caminho):
    return json.loads((EST / caminho).read_text(encoding="utf-8"))


def x(v, casas=2):
    return fmt(v, casas) + "×"


def ic(par, casas=2, sufixo=""):
    a, b = (fmt(v, casas) for v in par)
    return f"{a} a {b}{sufixo}" if par[0] < 0 else f"{a}–{b}{sufixo}"


def sinal(v, casas=3):
    if round(abs(v), casas) == 0:
        return fmt(0, casas)
    return ("+" if v >= 0 else "−") + fmt(abs(v), casas)


def ic_sinal(par, casas=3):
    return f"{sinal(par[0], casas)} a {sinal(par[1], casas)}"


class Relatorio2(Relatorio):
    def abrir(self, tema, titulo, resumo):
        n = self.c.getPageNumber()
        self.c.bookmarkPage(tema)
        self.c.addOutlineEntry(titulo, tema)
        self.faixa(M, A - 31, U, 1, LINHA)
        self.faixa(M, A - 31, n * U / PAGINAS, 2.5, VERDE)
        self.texto(M, A - 50, "DOCK     /     CASE 02     /     " + tema.upper(), 9, VERDE, "Helvetica-Bold")
        self.texto(L - M, A - 50, f"0{n}   /   0{PAGINAS}", 9, CINZA, "Helvetica-Bold", True)
        self.texto(M, A - 87, titulo, 26, MARINHO, "Times-Bold")
        self.y = A - 100
        self.p(resumo, 11.2, 15, VERDE, 10)


def decisao(d, v1, prep, tr_ic, esc_ic):
    m, r = v1["execucoes"], v1["resumo"]
    laco = tr_ic["treino_400"]["treino_s"]["R1->R4"]
    escala = esc_ic["escala_900"]["treino_s"]["P1T1->P4T1"]
    d.abrir("Decisão", "Previsão de fraude com GRU em CPU",
            "Recomendação: adotar o preparo revisado (P-todas), o treino T4 e quatro processos com uma "
            "thread cada. A revisão corrige a distribuição dos exemplos entre processos, permite retomar "
            "o treino e reduz o tempo. A qualidade do ranking da GRU não mudou.")
    d.numeros([(x(prep["PALL"]["ganho_mediano"]), "Preparo, P0 → P-todas", "IC 95%: " + ic(prep["PALL"]["ic95"]) + "×"),
               (x(laco["ganho_mediano"]), "Laço de treino, T1 → T4", "IC 95%: " + ic(laco["ic95"]) + "×"),
               (x(escala["ganho_mediano"]), "Escala, 1×1 → 4×1", "IC 95%: " + ic(escala["ic95"]) + "×")])
    d.h("O que a rede prevê")
    d.p("Cada exemplo é um par cliente e dia de corte c. O alvo vale 1 se houver ao menos uma fraude em "
        "(c, c + 30]. O gerador da Dock, com semente 0, produziu 252.831 transações de 2.000 clientes em "
        "240 dias. Os mesmos clientes aparecem nos cinco cortes: 6.000 pares de treino (60, 90 e 120) e "
        "4.000 de teste (150 e 180). A separação é temporal, não por cliente.")
    d.p("A GRU recebe as até 64 transações mais recentes antes do corte, de qualquer data, com cinco "
        "atributos por transação: log do valor padronizado com média e desvio do treino, canal, MCC/60, "
        "log(1 + dias desde a transação anterior) e fraude conhecida, que vale 1 só se a confirmação "
        "chegou até o corte. Não entram identificador do cliente, estabelecimento ou atributos fixos do "
        "cliente; o perfil aparece apenas pelas transações. O comprimento real ignora o preenchimento.")
    d.h("V1   /   Do gerador à avaliação, uma execução por versão")
    linhas = [["Etapa", "Original (P0 e T0)", "Revisão", "Ganho"]]
    for titulo, a, b in [("Geração compartilhada (s)", "geracao", "geracao"),
                         ("Preparo (s)", "preparo_original", "preparo"),
                         ("Comando de treino (s)", "R0", "R4")]:
        u, v = m[a]["tempo_s"], m[b]["tempo_s"]
        linhas.append([titulo, fmt(u), fmt(v), x(u / v)])
    linhas += [["Total (s)", fmt(r["original_s"]), fmt(r["revisado_s"]), x(r["aceleracao_total"])],
               ["Average precision (AP) no teste", fmt(m["R0"]["ap"], 4), fmt(m["R4"]["ap"], 4), "não se aplica"]]
    d.tabela(linhas, [40, 22, 18, 20], 4, 21)
    d.nota("T0 é o programa recebido, sem semente de treino registrada. T4 usa a semente 11. O comando inclui "
           "inicialização, treino, avaliação e encerramento. A V1 dá a visão do fluxo inteiro; as causas "
           "e os intervalos vêm das baterias das páginas 2, 3 e 6.")
    d.h("Como os números foram obtidos")
    d.p("Cada comparação de tempo é pareada: as versões rodam na mesma rodada, uma após a outra, e o ganho "
        "é a mediana das razões entre os tempos. A ordem segue quadrados de Williams, em que cada versão "
        "ocupa cada posição e precede cada outra o mesmo número de vezes; isso dilui, sem eliminar, efeitos "
        "de cache e de aquecimento do processador. Os intervalos de 95% vêm de bootstrap circular em blocos "
        "de rodadas vizinhas, com 10.000 reamostragens. Na AP, o bootstrap sorteia clientes.")
    d.nota("Ambiente: Apple M2 Pro, 10 núcleos (6 de desempenho e 4 de eficiência), 16 GiB, macOS ARM64, "
           "Python 3.12 e PyTorch com Gloo. Dados exclusivamente sintéticos.")
    d.fechar("Fontes: estudo/01_revisao/resultados   ·   estudo/02_preparo a 04_escala/resultados")


def preparo(d, dados, tempos):
    d.abrir("Preparo", "O custo de gravar 10.000 arquivos",
            "A gravação em blocos trouxe o maior ganho isolado. A revisão completa reduziu o tempo mediano "
            f"de {fmt(dados['P0']['tempo_mediano_s'], 2)} s para {fmt(dados['PALL']['tempo_mediano_s'], 2)} s "
            "e preservou as 10.000 amostras oficiais.")
    d.h("O que mudou entre as transações e os tensores")
    d.p("O original filtrava o histórico do cliente e copiava uma tabela por exemplo, gravando um arquivo "
        "por par. Cada variante aplica uma única mudança sobre P0: PA calcula as transformações uma vez por "
        "transação; PB localiza o fim do histórico no corte por busca binária, sem percorrer o histórico; "
        "PC reserva o tensor antes do laço; PD grava quatro arquivos (tensor, comprimentos, índice e "
        "metadados) em vez de 10.000. P-todas reúne as quatro. A comparação exata com o original cobriu "
        "índices, tensores, comprimentos, alvos e máscaras.")
    d.h("600 medições   /   Quatro mudanças isoladas e a revisão completa")
    linhas = [["Versão", "Tempo", "Mediana em s (IC 95%)", "Ganho (IC 95%)", "Mais rápida"]]
    barras = []
    for v, nome in [("P0", "Original"), ("PA", "Pré-cálculo"), ("PB", "Busca binária"),
                    ("PC", "Pré-alocação"), ("PD", "Blocos"), ("PALL", "P-todas")]:
        t = tempos["tempo_mediano_s"][v]
        barras.append(t["mediana"])
        rotulo = nome if v == "PALL" else f"{v}  {nome}"
        if v == "P0":
            linhas.append([rotulo, "", f"{fmt(t['mediana'])} ({ic(t['ic95'])})", "referência", "não se aplica"])
        else:
            item = dados[v]
            linhas.append([rotulo, "", f"{fmt(t['mediana'])} ({ic(t['ic95'])})",
                           f"{x(item['ganho_mediano'])} ({ic(item['ic95'])})", f"{item['mais_rapida']}/100"])
    d.tabela(linhas, [21, 17, 24, 22, 16], 6, 23, barras)
    d.nota("Barras desde zero. Cada uma das 100 rodadas executou as seis versões em processos novos, em série, "
           "com uma thread, os mesmos arquivos e ordem balanceada. O tempo vai da inicialização à saída, "
           "incluindo a gravação. Geração, pilotos, verificações e limpeza ficaram de fora. O cache não foi limpo.")
    d.h("Como ler o ganho e os intervalos")
    d.p("Em cada rodada, dividimos o tempo de P0 pelo da variante; o ganho é a mediana das 100 razões, e "
        "\"mais rápida\" conta as rodadas em que a variante venceu P0. Não dividimos as medianas da tabela. "
        "Os intervalos sorteiam com reposição blocos de seis rodadas consecutivas, o que preserva os pares e "
        "a dependência entre rodadas vizinhas (10.000 reamostragens, semente 42). Eles descrevem a mediana "
        "nesta máquina, não a próxima execução.")
    d.p("PC isolada não acelerou: o intervalo inclui 1× e ela venceu em 55 de 100 rodadas. Ela também elevou "
        "a mediana do pico de memória residente de 163,7 para 174,7 MiB. O tensor completo ocupa 12,8 MB em "
        "float32.")
    d.p("Limite da atribuição: P-todas também troca cópias de tabelas por fatias NumPy, e o ganho conjunto "
        "não é a soma dos isolados. Um fatorial com as 16 combinações, proposto e não executado, mediria as "
        "interações, por exemplo se PC ajuda quando PD está ativa.")
    d.fechar("Fontes: estudo/02_preparo/resultados/{medicoes.csv, resumo.json, ic_tempos.json}")


def treino(d, medianas, tr_ic):
    t, c = tr_ic["treino_400"]["treino_s"], tr_ic["treino_400"]["tempo_s"]
    ap = tr_ic["treino_400_ap"]
    d.abrir("Treino distribuído", "A leitura em memória explica o ganho",
            f"T4 terminou antes de T1 nas 100 sementes: {x(t['R1->R4']['ganho_mediano'])} no laço de treino "
            f"(IC 95%: {ic(t['R1->R4']['ic95'])}×) e {x(c['R1->R4']['ganho_mediano'])} no comando inteiro "
            f"(IC 95%: {ic(c['R1->R4']['ic95'])}×). Pesos e previsões de T2, T3 e T4 foram idênticos.")
    d.h("400 treinos   /   Uma mudança por versão, acumuladas")
    d.p("Para cada semente de 1 a 100, quatro treinos do zero, em série, em ordem balanceada (25 ciclos de "
        "Williams). Mantivemos a GRU de 64 unidades, perda binária com logits, Adam a 0,01, 300 passos e dois "
        "processos DDP com Gloo, cada um com uma thread e lote de 64. O laço de treino são os 300 passos "
        "repetidos: ler o lote, calcular a perda, sincronizar os gradientes entre os processos, atualizar os "
        "pesos e gravar o checkpoint a cada 50 passos. Vale o tempo do processo mais lento, sem inicialização "
        "nem avaliação.")
    linhas = [["Versão", "Laço (s)", "Comando (s)", "Ganho no laço (IC 95%)", "Mais rápida"]]
    pares = [None, "R1->R2", "R2->R3", "R3->R4"]
    for (nome, r), par in zip(zip(("T1  controle", "T2  correção", "T3  desempenho", "T4  retomada"),
                                  medianas.values()), pares, strict=True):
        ganho = "referência" if par is None else f"{x(t[par]['ganho_mediano'])} ({ic(t[par]['ic95'])})"
        mais = "não se aplica" if par is None else f"{t[par]['mais_rapida']}/100"
        linhas.append([nome, fmt(r["treino_s"]), fmt(r["tempo_s"]), ganho, mais])
    linhas.append(["T1 → T4", "", "", f"{x(t['R1->R4']['ganho_mediano'])} ({ic(t['R1->R4']['ic95'])})",
                   f"{t['R1->R4']['mais_rapida']}/100"])
    d.tabela(linhas, [22, 13, 15, 31, 19], 5, 21)
    d.nota("Medianas. Cada ganho compara a versão com a anterior, na mesma semente. Intervalos por bootstrap "
           "circular em blocos de quatro rodadas, um ciclo de Williams, com 10.000 reamostragens.")
    d.h("T2   /   Correção: cada processo vê metade dos exemplos")
    d.p("O DDP soma os gradientes, mas não divide os dados. Em T1, como no original, os dois processos "
        "embaralhavam a base inteira: 12.000 consumos para 6.000 pares na primeira época. Em T2, o "
        "DistributedSampler divide uma permutação global, renovada a cada época, e cada processo recebe "
        "3.000 pares sem interseção. Com o número de passos fixo, não há ganho de tempo; a mudança é de "
        "correção.")
    d.h("T3   /   Desempenho: o lote inteiro em memória")
    d.p("Em vez de abrir 64 arquivos por lote, cada processo carrega os blocos uma vez e seleciona o lote por "
        "índice (index_select). A leitura acumulada mediana do processo 0 caiu de 4,73 s para 0,013 s, e o "
        "pico de memória residente subiu 21,6 MiB na mediana.")
    d.h("T4   /   Retomada: checkpoint completo, sem custo de tempo")
    d.p("O original salvava só os pesos. T4 grava pesos, estado do Adam, passo, sementes dos geradores "
        "aleatórios e posição nos lotes, por escrita atômica: grava um arquivo temporário e só então "
        "substitui o anterior. Interrompido no passo 150 e retomado, o treino terminou idêntico ao contínuo "
        "em pesos, previsões, Adam e ordem dos lotes. A retomada exige a mesma topologia.")
    d.p(f"AP: a média nas 100 sementes passou de 0,25075 em T1 para 0,25187 em T4, diferença de "
        f"{sinal(ap['media'], 5)} (IC 95%: {ic_sinal(ap['ic95'], 5)}), com {ap['aumentos']} aumentos e "
        f"{ap['quedas']} quedas. A revisão não mudou a qualidade do ranking.")
    d.fechar("Fontes: estudo/03_treino/resultados/{medicoes.csv, equivalencia.json, ic.json}")


def validade(d, ic_cen, gru_b):
    ga, gb = ic_cen["cenarios"]["A"]["gru"], ic_cen["cenarios"]["B"]["gru"]
    d.abrir("Validade temporal", "O que já se sabia no dia 150?",
            "No dia 150, a GRU já via a compra fraudulenta do cliente 52, feita no dia 149,73, com fraude "
            "conhecida igual a zero: a confirmação só chegou no dia 163,58. A mesma compra torna positivo o "
            "alvo do corte 120, cujo rótulo só fica completo no dia 171.")
    d.h("Quando cada rótulo fica completo")
    d.p("O alvo de um corte c olha 30 dias à frente, e a confirmação de uma fraude leva até 21 dias. Por isso "
        "o rótulo só está completo em c + 51. O histórico já respeitava a data de confirmação; a questão é "
        "quais rótulos de treino estariam disponíveis na data da previsão.")
    d.tabela([["Corte", "Uso", "Rótulo completo no dia", "Disponível no dia 150", "Disponível no dia 180"],
              ["60", "treino", "111", "sim", "sim"],
              ["90", "treino", "141", "sim", "sim"],
              ["120", "treino", "171", "não", "sim"],
              ["150", "teste", "201", "não", "não"],
              ["180", "teste", "231", "não", "não"]], [12, 14, 26, 24, 24], 3, 19)
    d.h("Dois cenários de treino, o mesmo teste")
    d.p("O cenário A segue o enunciado: treino em 60, 90 e 120 e teste em 150 e 180. Ele é retrospectivo, "
        "porque usa o rótulo do corte 120 antes de ele existir no dia 150. O cenário B treina só com 60 e 90, "
        "o que já se sabia no dia 150, e usa esse modelo sem retreino até o dia 180. Os dois cenários pontuam "
        "os mesmos 4.000 pares, de modo que a diferença entre eles mede o efeito de treinar com o corte 120. "
        "No cenário B, a normalização do valor também é ajustada só até o dia 90.")
    linhas = [["GRU (M0)", "Treino", "AP conjunta (IC 95%)", "AP em 150", "AP em 180"]]
    for nome, treino, g in (("Cenário A", "60, 90, 120", ga), ("Cenário B", "60, 90", gb)):
        linhas.append([nome, treino, f"{fmt(g['conjunta']['ap'], 3)} ({ic(g['conjunta']['ic95'], 3)})",
                       fmt(g["150"]["ap"], 3), fmt(g["180"]["ap"], 3)])
    d.tabela(linhas, [16, 18, 30, 18, 18], altura=21)
    d.nota(f"Prevalência de {fmt(100 * 184 / 2000, 1)}% em 150 e {fmt(100 * 201 / 2000, 2)}% em 180. A GRU do "
           "cenário B é o modelo do dia 150 já publicado, aplicado também ao corte 180 com os mesmos pesos; "
           "no corte 150 os escores reproduzem os publicados, com diferença máxima abaixo de 0,000001.")
    d.h("Como medimos a qualidade")
    d.p("A average precision (AP) resume o ranking de risco: percorre os clientes do maior para o menor "
        "escore e pondera a precisão pelos ganhos de sensibilidade. O acaso vale a prevalência, cerca de 9,6%. "
        "Usamos a AP conjunta dos 4.000 pares, que ordena os dois cortes juntos. O intervalo sorteia os 2.000 "
        "clientes com reposição, cada um com todas as suas linhas, 2.000 vezes (semente 2026). Nas "
        "diferenças, os modelos são avaliados na mesma amostra, o que torna a comparação pareada.")
    d.p("Para a GRU, treinar com o corte 120 praticamente não mudou a AP conjunta "
        f"({sinal(ic_cen['a_menos_b']['gru']['delta'])}; IC 95%: {ic_sinal(ic_cen['a_menos_b']['gru']['ic95'])}).")
    d.fechar("Fontes: estudo/05_challenger/resultados_cenarios/{gru_B, ic.json}")


def modelos(d, res, ic_cen):
    A, B = ic_cen["cenarios"]["A"], ic_cen["cenarios"]["B"]
    k_a, k_b = res["A"]["boruta"]["n_atributos"], res["B"]["boruta"]["n_atributos"]
    d.abrir("Modelos", "Sem o corte 120, só o M1 supera a GRU",
            "No cenário A, o LightGBM completo (M2) e o Boruta (M3) superam a GRU com intervalos acima de zero. "
            "No cenário B, sem o corte 120, só o LightGBM de 12 atributos (M1) supera a GRU; o completo empata "
            "e o Boruta fica abaixo, sem confiança. Os modelos com mais atributos são os que mais dependem do 120.")
    d.h("Quatro modelos, os mesmos pares")
    d.p(f"M0 é a GRU T4, com os hiperparâmetros do código original. M1 é um LightGBM com os 12 atributos de "
        f"referência do case; M2 usa 231 atributos agregados em janelas de 5 a 60 dias e no histórico inteiro; "
        f"M3 usa os confirmados pelo Boruta ({k_a} no cenário A, {k_b} no B). Os atributos usam só dados até o corte.")
    d.p("Cada LightGBM teve sua própria busca no Optuna, com 40 tentativas, mesmo espaço e mesma semente: ajuste "
        "no corte 60, escolha pela AP no último corte de treino (120 em A, 90 em B) e retreino final em todos os "
        "cortes do cenário. A GRU não tem busca; é a única assimetria entre os modelos.")
    linhas = [["Modelo", "A: AP", "A: dif. vs. GRU (IC 95%)", "B: AP", "B: dif. vs. GRU (IC 95%)"]]
    for m in ("gru", "dock12", "completo", "boruta"):
        linha = [NOMES[m]]
        for r in (A, B):
            g = r[m]["conjunta"]
            linha.append(fmt(g["ap"], 3))
            linha.append("referência" if m == "gru" else f"{sinal(g['delta_vs_gru'])} ({ic_sinal(g['delta_ic95'])})")
        linhas.append(linha)
    d.tabela(linhas, [20, 11, 29, 11, 29], altura=21)
    d.nota("AP conjunta nos 4.000 pares dos cortes 150 e 180; os intervalos da AP estão no repositório. Dif.: diferença de AP para a GRU do mesmo cenário, "
           "com bootstrap pareado de clientes.")
    linhas = [["Modelo", "A em 150", "A em 180", "B em 150", "B em 180", "A − B (IC 95%)"]]
    for m in ("gru", "dock12", "completo", "boruta"):
        amb = ic_cen["a_menos_b"][m]
        linhas.append([NOMES[m], fmt(A[m]["150"]["ap"], 3), fmt(A[m]["180"]["ap"], 3), fmt(B[m]["150"]["ap"], 3),
                       fmt(B[m]["180"]["ap"], 3), f"{sinal(amb['delta'])} ({ic_sinal(amb['ic95'])})"])
    d.tabela(linhas, [20, 13, 13, 13, 13, 28], altura=19)
    d.nota("AP por corte e efeito de incluir o corte 120 no treino (AP conjunta de A menos a de B, mesmo modelo).")
    shap = list(res["A"]["completo"]["shap"]["top"])[:3]
    d.h("Como ler")
    d.p("A comparação com a GRU é direta dentro de cada cenário; entre cenários, A − B mostra quanto cada modelo "
        "depende do corte 120. Na GRU e no M1 a diferença é pequena e incerta; M2 e M3 perdem AP sem esse corte. "
        "Uma explicação coerente, não testada: o gerador aumenta o risco de um dos perfis de cliente a partir "
        "do dia 120, e só o corte 120 tem alvo depois dessa mudança. Modelos com muitos atributos aproveitam "
        "esse exemplo do regime novo; sem ele, ajustam-se ao regime antigo. No M2 do cenário A, os atributos "
        f"de maior |SHAP| médio são {', '.join(shap)}.")
    d.nota("Limites: os intervalos refletem só a amostra de teste, com os modelos fixos, sem a variação de "
           "retreinar ou repetir a busca. São seis comparações sem correção para múltiplos testes, e vários "
           "limites ficam perto de zero. Dados sintéticos; SHAP descreve o modelo, não causas de fraude.")
    d.fechar("Fontes: estudo/05_challenger/resultados_cenarios/{resumo.json, ic.json, A, B}")


def escala(d, esc, esc_ic):
    t, c = esc_ic["escala_900"]["treino_s"], esc_ic["escala_900"]["tempo_s"]
    med = esc["medianas_e_extremos_ap"]
    d.abrir("Escala e próximos passos", "Quatro processos, uma thread cada",
            f"4×1 teve o menor laço em 100 de 100 rodadas: {x(t['P1T1->P4T1']['ganho_mediano'])} contra 1×1 "
            f"(IC 95%: {ic(t['P1T1->P4T1']['ic95'])}×) e {x(c['P1T1->P4T1']['ganho_mediano'])} no comando "
            f"inteiro. Acrescentar threads aos quatro processos piorou o tempo.")
    d.h("900 treinos   /   Processos × threads, laço mediano em segundos")
    d.p("Cruzamos 1, 2 e 4 processos (p) com 1, 2 e 4 threads por processo (t): nove configurações do T4 em "
        "100 rodadas, 900 execuções em série, lote global 128 e 300 passos. A notação p×t dá processos × "
        "threads.")
    linhas = [["Processos", "1 thread", "2 threads", "4 threads"]]
    for p in (1, 2, 4):
        linhas.append([f"{p} processo" + ("s" if p > 1 else ""),
                       *[fmt(med[f"P{p}T{q}"]["treino_s"], 2) for q in (1, 2, 4)]])
    d.tabela(linhas, [31, 23, 23, 23], 3, 19)
    linhas = [["Contraste no laço", "Ganho (IC 95%)", "Mais rápida"]]
    for par, rotulo in (("P1T1->P4T1", "1×1 → 4×1"), ("P2T1->P4T1", "2×1 → 4×1"),
                        ("P1T2->P2T1", "1×2 → 2×1, mesmas duas threads"), ("P4T4->P4T1", "4×4 → 4×1")):
        linhas.append([rotulo, f"{x(t[par]['ganho_mediano'])} ({ic(t[par]['ic95'])})", f"{t[par]['mais_rapida']}/100"])
    d.tabela(linhas, [46, 32, 22], altura=19)
    d.nota("Ganho: mediana das razões pareadas por rodada. Intervalos por bootstrap circular em blocos de 18 "
           "rodadas, um ciclo de Williams. 4×4 → 4×1 equivale a dizer que 4×4 levou 1,43 vez o tempo de 4×1.")
    d.p("Com o mesmo orçamento de duas threads, dividir o trabalho em processos reduziu o laço em 42%. Em 4×4 "
        "há 16 threads para 10 núcleos: o sistema alterna threads, parte delas cai nos núcleos de eficiência, "
        "e o DDP espera o processo mais lento a cada soma de gradientes. A GRU é pequena demais para que "
        "dividir cada conta entre threads compense a coordenação. Os resultados valem para esta CPU e estes "
        "três níveis.")
    d.h("Próximos passos")
    d.p("1. Localizar o limite em CPU com o PyTorch Profiler, separando cálculo, comunicação e avaliação "
        "serial. 2. Em GPU, repetir o cuidado: um processo por GPU com NCCL, lote global fixo e os mesmos "
        "índices, medindo tempo do processo mais lento, vazão, memória e eficiência S(p)/p antes de adotar "
        "mais GPUs; nada disso foi medido. 3. Com dados reais, validar em mais datas e por cliente novo, "
        "repetindo o cenário B, já que a vantagem dos LightGBM com muitos atributos dependeu do corte 120.")
    d.nota("Autoria e IA. A Dock forneceu o gerador e o código original. Assistentes de IA (Grok Build e Claude) "
           "apoiaram planejamento, revisão de código, testes, execução, análise e redação. Os números vêm das "
           "execuções locais; o PDF é gerado com ReportLab.")
    d.fechar("Fontes: estudo/04_escala/resultados/{resumo.json, ic.json}   ·   estudo/04_escala/GPU.md")


def montar():
    v1 = json.loads((EST / "01_revisao/resultados/metricas.json").read_text())
    prep, tempos = ler("02_preparo/resultados/resumo.json"), ler("02_preparo/resultados/ic_tempos.json")
    tr_ic, esc, esc_ic = ler("03_treino/resultados/ic.json"), ler("04_escala/resultados/resumo.json"), ler("04_escala/resultados/ic.json")
    res, ic_cen = ler("05_challenger/resultados_cenarios/resumo.json"), ler("05_challenger/resultados_cenarios/ic.json")
    gru_b = ler("05_challenger/resultados_cenarios/gru_B/resumo.json")
    saida = BytesIO()
    d = Relatorio2(saida)
    d.c.setTitle("Previsão de fraude com GRU | Treino em escala e dados | versão 2")
    decisao(d, v1, prep, tr_ic, esc_ic)
    preparo(d, prep, tempos)
    treino(d, treinos(), tr_ic)
    validade(d, ic_cen, gru_b)
    modelos(d, res, ic_cen)
    escala(d, esc, esc_ic)
    d.c.save()
    return saida.getvalue()


if __name__ == "__main__":
    if DESTINO.exists():
        raise FileExistsError(f"{DESTINO} já existe; renomeie ou apague antes de gerar de novo")
    pdf = montar()
    DESTINO.write_bytes(pdf)
    print(DESTINO, f"{PAGINAS} páginas")
