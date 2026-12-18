"""Case 02 report, written to follow the presentation section by section.

At the root: ./ativar.sh -B documentacao/relatorio.py
Reads only results published in estudo/*/resultados (see consolidar_cenarios.py) and
writes entrega/relatorio.pdf. Earlier generators are kept in the git history.
"""
import csv
import json
from io import BytesIO
from pathlib import Path
from statistics import median

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

RAIZ = Path(__file__).resolve().parents[1]
EST = RAIZ / "estudo"
DESTINO = Path(__import__("os").environ.get("RELATORIO_DESTINO", RAIZ / "entrega/relatorio.pdf"))
PAGINAS = 5
L, A = A4
M = 46
U = L - 2 * M
MARINHO, VERDE, CINZA = "#132F43", "#00706B", "#435C6B"
GELO, MENTA, LINHA = "#F1F5F7", "#E2F3ED", "#CEDCE0"


# ---------- formatting ----------

def fmt(v, casas=2):
    return f"{v:,.{casas}f}".translate(str.maketrans(",.", ".,"))


def vezes(v, casas=2):
    return fmt(v, casas) + "×"


def faixa_ic(par, casas=2):
    return f"{fmt(par[0], casas)}–{fmt(par[1], casas)}"


def sinal(v, casas=3):
    if round(abs(v), casas) == 0:
        return fmt(0, casas)
    return ("+" if v > 0 else "−") + fmt(abs(v), casas)


def dif_ic(v, par, casas=3):
    return f"{sinal(v, casas)} ({sinal(par[0], casas)} a {sinal(par[1], casas)})"


def ler(caminho):
    return json.loads((EST / caminho).read_text(encoding="utf-8"))


def medianas_treino():
    grupos = {}
    with (EST / "03_treino/resultados/medicoes.csv").open(encoding="utf-8", newline="") as f:
        for linha in csv.DictReader(f):
            grupos.setdefault(linha["versao"], []).append(linha)
    if any(len(g) != 100 for g in grupos.values()):
        raise ValueError("Bateria de treino incompleta")
    return {v: {k: median(float(r[k]) for r in g) for k in ("treino_s", "tempo_s")} | {
        "ap": sum(float(r["ap"]) for r in g) / len(g)} for v, g in grupos.items()}


# ---------- page layout ----------

class Relatorio:
    def __init__(self, saida):
        self.c = Canvas(saida, pagesize=A4)
        self.c.setTitle("Previsão de fraude com GRU: treino em escala e dados")
        self.c.setAuthor("André Carneiro")
        self.c.setSubject("Preparo, treino distribuído, escala em CPU e modelo alternativo")
        self.y = A

    def texto(self, x, y, valor, tamanho, cor=MARINHO, fonte="Helvetica", direita=False, limite=U):
        largura = self.c.stringWidth(valor, fonte, tamanho)
        if largura > limite + 0.1:
            raise ValueError(f"Texto excede {limite:.1f} pt: {valor} ({largura:.1f} pt)")
        self.c.setFont(fonte, tamanho)
        self.c.setFillColor(HexColor(cor))
        self.c.drawString(x - largura if direita else x, y, valor)

    def faixa(self, x, y, largura, altura, cor):
        self.c.setFillColor(HexColor(cor))
        self.c.rect(x, y, largura, altura, fill=1, stroke=0)

    def paragrafo(self, texto, corpo, altura, cor, fonte="Helvetica", depois=8):
        p = Paragraph(texto, ParagraphStyle("p", fontName=fonte, fontSize=corpo, leading=altura,
                                            textColor=HexColor(cor)))
        _, h = p.wrap(U, A)
        p.drawOn(self.c, M, self.y - h)
        self.y -= h + depois

    def abrir(self, secao, titulo, abertura):
        n = self.c.getPageNumber()
        self.c.bookmarkPage(secao)
        self.c.addOutlineEntry(secao, secao)
        self.faixa(M, A - 31, U, 1, LINHA)
        self.faixa(M, A - 31, n * U / PAGINAS, 2.5, VERDE)
        self.texto(M, A - 50, secao.upper(), 9, VERDE, "Helvetica-Bold")
        self.texto(L - M, A - 50, f"{n} de {PAGINAS}", 9, CINZA, "Helvetica-Bold", True)
        self.y = A - 62
        self.paragrafo(titulo, 17, 20, MARINHO, "Times-Bold", 6)
        self.paragrafo(abertura, 10, 13.2, VERDE, depois=4)

    def fechar(self):
        if self.y < 50:
            raise ValueError(f"Página {self.c.getPageNumber()}: texto invadiu o rodapé (y = {self.y:.1f})")
        self.faixa(M, 45, U, 0.7, LINHA)
        self.texto(M, 30, "Case 02 da Dock  ·  Treino em escala e dados", 8.5, CINZA)
        self.texto(L - M, 30, "Dados sintéticos", 8.5, CINZA, direita=True)
        self.c.showPage()

    def h(self, titulo):
        self.y -= 2
        self.texto(M, self.y - 12, titulo, 11, MARINHO, "Helvetica-Bold")
        self.y -= 17

    def p(self, texto):
        self.paragrafo(texto, 9.4, 12.4, MARINHO, depois=5)

    def nota(self, texto):
        self.paragrafo(texto, 7.9, 10.2, CINZA, depois=5)

    def tabela(self, linhas, larguras, destaque=None, altura=19, alinhar_esquerda=1, barras=None):
        """Widths in percent; the first `alinhar_esquerda` columns are left aligned."""
        if sum(larguras) != 100:
            raise ValueError(larguras)
        for i, linha in enumerate(linhas):
            self.y -= altura
            fundo = MARINHO if not i else MENTA if i == destaque else GELO if i % 2 else "#FFFFFF"
            self.faixa(M, self.y, U, altura, fundo)
            x = M
            for j, (v, pct) in enumerate(zip(linha, larguras, strict=True)):
                w = pct * U / 100
                if barras and i and j == barras[0] and barras[1][i - 1]:
                    self.faixa(x + 6, self.y + altura / 2 - 3, (w - 12) * barras[1][i - 1] / max(barras[1]),
                               6, VERDE if i == destaque else "#7999A7")
                esquerda = j < alinhar_esquerda
                self.texto(x + 6 if esquerda else x + w - 6, self.y + altura / 2 - 3, v, 8.4 if i else 8.6,
                           "#FFFFFF" if not i else MARINHO, "Helvetica-Bold" if not i else "Helvetica",
                           not esquerda, w - 12)
                x += w
        self.faixa(M, self.y, U, 0.6, LINHA)
        self.y -= 6


# ---------- pages ----------

def contexto(d, r):
    prep, laco, esc = r["prep"], r["laco"], r["esc"]
    d.abrir("Contexto, diagnóstico e método", "Previsão de fraude por cliente, com treino distribuído em CPU",
            f"O preparo ficou {fmt(prep['ganho_mediano'])} vezes mais rápido com dados idênticos, o laço de treino caiu "
            f"44% sem mudar pesos nem previsões e, nesta CPU, quatro processos de uma thread treinaram "
            f"{fmt(esc['ganho_mediano'])} vezes mais rápido que um. Recomendamos adotar essas mudanças e tratar o "
            "LightGBM de 12 atributos como candidato a validar.")
    d.h("O pipeline e o problema")
    d.p("O gerador sintético produz 252.831 transações de 2.000 clientes em 240 dias, com a fraude marcada em cada "
        "transação e a data em que foi confirmada. Em cada dia de corte c, a pergunta é se o cliente terá ao menos "
        "uma fraude nos 30 dias seguintes; como a confirmação leva até 21 dias, o rótulo só fica completo em c + 51. "
        "Os cortes 60, 90 e 120 formam o treino e os cortes 150 e 180, o teste, com prevalência de 8,3% a 10,1% por "
        "corte. Treino e teste se separam pelo tempo: os mesmos clientes aparecem nos cinco cortes.")
    d.p("O preparo transforma o histórico em sequências com as 64 transações mais recentes até o corte, cada uma com "
        "cinco features: o log do valor padronizado, o canal, a categoria do estabelecimento (MCC) dividida por 60, o "
        "log de um mais o intervalo desde a transação anterior e a fraude já confirmada no corte. Nenhum identificador "
        "ou atributo fixo do cliente entra no tensor. O treino usa uma GRU, rede recorrente que lê as transações em "
        "ordem, com DDP (distributed data parallel) em dois processos de CPU, e a avaliação usa a average precision "
        "(AP), que mede a qualidade do ranking de risco; o acaso vale a prevalência.")
    d.h("Diagnóstico: onde estava o tempo")
    d.p("A leitura do código e as medições apontaram quatro problemas. O preparo percorria o histórico de cada cliente "
        "a cada corte, recalculava transformações em cada janela e gravava um arquivo por exemplo, mais de 10 mil. "
        "O treino abria um desses arquivos para cada exemplo de cada lote. Os dois processos do DDP liam a base "
        "inteira, em vez de metades diferentes, e somavam gradientes dos mesmos dados. O checkpoint guardava só os "
        "pesos, o que impede retomar um treino interrompido do ponto exato.")
    d.h("Método: uma mudança por vez, comparações pareadas")
    d.p("Cada versão acrescenta uma única mudança sobre a anterior, com os mesmos dados. As versões rodam em sequência "
        "na mesma rodada, em ordem de Williams, em que cada versão roda antes de cada outra o mesmo número de vezes, "
        "o que dilui efeitos de cache e do aquecimento do processador. O ganho é a mediana das razões de tempo na "
        "mesma rodada, com intervalo de confiança de 95% por bootstrap em blocos de rodadas vizinhas e 10.000 "
        "reamostragens; nos modelos, o bootstrap sorteia clientes. Antes de comparar tempos, conferimos que as "
        "versões produziam os mesmos dados e os mesmos pesos.")
    d.tabela([["Etapa", "O que variou", "Execuções"],
              ["Preparo", "P0 (original), quatro mudanças isoladas (PA a PD) e todas juntas (P-todas), 100 rodadas", "600"],
              ["Treino", "T1 (controle) a T4, uma mudança por versão, 100 sementes", "400"],
              ["Escala", "1, 2 e 4 processos × 1, 2 e 4 threads, 100 rodadas", "900"],
              ["Modelo", "GRU contra três LightGBM, em dois cenários de treino com o mesmo teste", "4.000 pares"]],
             [12, 72, 16], altura=16, alinhar_esquerda=2)
    d.fechar()


def preparo(d, resumo, tempos):
    pall = resumo["PALL"]
    d.abrir("Resultados: preparo", "O preparo ficou 15 vezes mais rápido, sem mudar os dados",
            f"A revisão completa reduziu o tempo mediano de {fmt(tempos['P0']['mediana'])} s para "
            f"{fmt(tempos['PALL']['mediana'])} s, um ganho de {fmt(pall['ganho_mediano'])} vezes (IC 95%: "
            f"{faixa_ic(pall['ic95'])}), e venceu as 100 rodadas. Os tensores são idênticos aos do original.")
    linhas = [["Versão", "O que muda", "", "Tempo mediano", "Ganho sobre P0", "Mais rápida"]]
    barras = []
    for v, rotulo, muda in [("P0", "P0", "código recebido"), ("PA", "PA", "pré-cálculo"),
                            ("PB", "PB", "busca binária"), ("PC", "PC", "pré-alocação"),
                            ("PD", "PD", "blocos"), ("PALL", "P-todas", "as quatro juntas")]:
        t = tempos[v]
        barras.append(t["mediana"])
        ganho = "referência" if v == "P0" else f"{vezes(resumo[v]['ganho_mediano'])} ({faixa_ic(resumo[v]['ic95'])})"
        mais = "" if v == "P0" else f"{resumo[v]['mais_rapida']} de 100"
        linhas.append([rotulo, muda, "", f"{fmt(t['mediana'])} s ({faixa_ic(t['ic95'])})", ganho, mais])
    d.tabela(linhas, [9, 22, 11, 22, 22, 14], destaque=6, altura=18, alinhar_esquerda=3, barras=(2, barras))
    d.nota("Entre parênteses, intervalos de 95%, por bootstrap circular em blocos de seis rodadas. Barras proporcionais "
           "ao tempo mediano. O ganho é a mediana das 100 razões entre P0 e a versão na mesma rodada; a última coluna "
           "conta as rodadas em que a versão venceu P0.")
    d.h("Hipóteses e evidências")
    d.p(f"Testamos quatro hipóteses, cada mudança sozinha sobre o original. Calcular as transformações uma vez por "
        f"transação (PA) rendeu {vezes(resumo['PA']['ganho_mediano'])}; achar o fim do histórico por busca binária, sem "
        f"percorrê-lo (PB), {vezes(resumo['PB']['ganho_mediano'])}; e gravar quatro arquivos em blocos em vez de um por "
        f"exemplo (PD), {vezes(resumo['PD']['ganho_mediano'])}, o maior ganho isolado. Reservar o tensor antes do laço "
        f"(PC) não mudou o tempo: o intervalo inclui 1, a versão venceu {resumo['PC']['mais_rapida']} das 100 rodadas e "
        "o pico de memória subiu um pouco. A fórmula das features não muda; o intervalo entre transações e a fraude "
        "confirmada continuam calculados a cada corte, porque dependem da data do corte.")
    d.h("Juntas, as mudanças rendem muito mais do que separadas")
    d.p("O ganho conjunto é bem maior do que a combinação dos ganhos isolados: removido um gargalo, o seguinte passa a "
        "dominar. A revisão completa também troca cópias de tabelas por fatias de arrays, o que não está em nenhuma "
        "versão isolada; essa é a principal limitação da atribuição. Um fatorial com as quatro mudanças, em 16 "
        "combinações, mediria as interações; ele foi proposto, mas não executado.")
    d.h("Trade-offs")
    d.p("A versão revisada troca 10 mil arquivos pequenos por quatro blocos, o que exige carregar um bloco inteiro "
        "para ler um exemplo. Com 10 mil exemplos isso é irrelevante; numa base muito maior, os blocos precisariam ser "
        "particionados, o que é também o desenho proposto para vários nós.")
    d.fechar()


def treino(d, med, ic_tr):
    t, c, ap = ic_tr["treino_400"]["treino_s"], ic_tr["treino_400"]["tempo_s"], ic_tr["treino_400_ap"]
    d.abrir("Resultados: treino", "Ler os dados em memória reduziu o laço de treino em 44%, e o checkpoint completo "
            "não custou tempo",
            f"De T1 a T4, o laço ficou {fmt(t['R1->R4']['ganho_mediano'])} vez mais rápido (IC 95%: "
            f"{faixa_ic(t['R1->R4']['ic95'])}) e o treino completo, {fmt(c['R1->R4']['ganho_mediano'])} vez. A "
            "qualidade do modelo não mudou.")
    d.p("Chamamos de laço de treino os 300 passos repetidos: ler um lote de 64 exemplos, calcular a perda, sincronizar "
        "os gradientes, atualizar os pesos e gravar o checkpoint a cada 50 passos, no processo mais lento, sem "
        "inicialização nem avaliação. Para cada semente de 1 a 100, as quatro versões rodaram do zero, em ordem "
        "balanceada. A rede, a perda e o otimizador Adam são os do código original.")
    linhas = [["Versão", "O que muda", "Laço (s)", "Ganho no laço", "Mais rápida"]]
    for v, nome, muda, par in [("R1", "T1  controle", "reproduz o original, com tempos medidos", None),
                               ("R2", "T2  correção", "cada processo com metade dos dados", "R1->R2"),
                               ("R3", "T3  desempenho", "leitura em memória, por índice", "R2->R3"),
                               ("R4", "T4  retomada", "checkpoint completo", "R3->R4")]:
        ganho = "referência" if par is None else f"{vezes(t[par]['ganho_mediano'])} ({faixa_ic(t[par]['ic95'])})"
        linhas.append([nome, muda, fmt(med[v]["treino_s"]), ganho, "" if par is None else f"{t[par]['mais_rapida']} de 100"])
    linhas.append(["T1 → T4", "as três mudanças juntas", "",
                   f"{vezes(t['R1->R4']['ganho_mediano'])} ({faixa_ic(t['R1->R4']['ic95'])})",
                   f"{t['R1->R4']['mais_rapida']} de 100"])
    d.tabela(linhas, [17, 37, 10, 22, 14], destaque=5, altura=17, alinhar_esquerda=2)
    d.nota(f"Medianas em 100 sementes; entre parênteses, intervalos de 95%. Cada ganho compara a versão com a anterior na "
           f"mesma semente. Treino completo, com inicialização e avaliação: {fmt(med['R1']['tempo_s'])} s em T1 e "
           f"{fmt(med['R4']['tempo_s'])} s em T4.")
    d.h("T2 corrige, mas não acelera")
    d.p("No original, os dois processos embaralhavam e liam a base inteira: 12.000 leituras para 6.000 exemplos por "
        "época. Com o DistributedSampler do PyTorch, cada processo recebe uma metade diferente a cada época. Como o "
        "número de passos é fixo, o tempo não muda; a mudança é de correção.")
    d.h("T3 acelera")
    d.p("Em vez de abrir um arquivo por exemplo, 64 a cada lote, cada processo carrega uma única vez os blocos do novo "
        "preparo e monta o lote selecionando as linhas pelo índice. A leitura acumulada do processo caiu de 4,7 s para "
        "0,01 s, e daí vem quase todo o ganho. O custo é memória: o pico subiu cerca de 22 MiB por processo, o que "
        "limita a abordagem a bases que cabem na RAM de cada máquina.")
    d.h("T4 permite retomar, sem custo de tempo")
    d.p("T4 grava também o estado do Adam, o passo, as sementes e a posição nos lotes, escrevendo um arquivo temporário "
        "e só então substituindo o anterior. Interrompido no passo 150 e retomado, o treino terminou idêntico ao "
        "contínuo em pesos, previsões, estado do Adam e ordem dos lotes. A retomada exige o mesmo número de processos.")
    d.p(f"A AP média nas 100 sementes foi de {fmt(med['R1']['ap'], 4)} em T1 e {fmt(med['R4']['ap'], 4)} em T4, uma "
        f"diferença de {sinal(ap['media'], 4)} (IC 95%: {sinal(ap['ic95'][0], 4)} a {sinal(ap['ic95'][1], 4)}). T2, T3 e "
        "T4 produziram pesos idênticos em cada semente.")
    d.fechar()


def escala(d, esc, ic_esc, reg):
    t, c = ic_esc["escala_900"]["treino_s"], ic_esc["escala_900"]["tempo_s"]
    med = esc["medianas_e_extremos_ap"]
    b0, bp, bt, bpt = reg["coeficiente"]
    d.abrir("Resultados: escala e próximos passos", "Quatro processos com uma thread cada foram a melhor configuração",
            f"Com quatro processos de uma thread (4×1), o laço ficou {fmt(t['P1T1->P4T1']['ganho_mediano'])} vezes mais "
            f"rápido que com um (IC 95%: {faixa_ic(t['P1T1->P4T1']['ic95'])}), e o treino completo, "
            f"{fmt(c['P1T1->P4T1']['ganho_mediano'])} vez. Acrescentar threads a esses processos piorou o tempo.")
    d.p("Cruzamos 1, 2 e 4 processos com 1, 2 e 4 threads por processo, cada combinação um treino T4 completo com o "
        "mesmo lote global de 128 exemplos dividido entre os processos, em 100 rodadas, num total de 900 treinos.")
    linhas = [["Laço mediano (s)", "1 thread", "2 threads", "4 threads", "Contraste", "Ganho (IC 95%)"]]
    contr = [("P1T1->P4T1", "1×1 → 4×1"), ("P2T1->P4T1", "2×1 → 4×1"), ("P1T2->P2T1", "1×2 → 2×1")]
    for p, (par, rot) in zip((1, 2, 4), contr):
        linhas.append([f"{p} processo" + ("s" if p > 1 else ""), *[fmt(med[f"P{p}T{q}"]["treino_s"]) for q in (1, 2, 4)],
                       rot, f"{vezes(t[par]['ganho_mediano'])} ({faixa_ic(t[par]['ic95'])})"])
    d.tabela(linhas, [18, 11, 11, 11, 20, 29], altura=17, alinhar_esquerda=1)
    d.p(f"Uma regressão com os níveis codificados em −1, 0 e +1 resume a interação: laço = {fmt(b0)} − {fmt(-bp)}·P + "
        f"{fmt(bt)}·T + {fmt(bpt)}·P·T (R² de {fmt(reg['r2'])}). Com um processo, cada degrau de threads economiza "
        f"cerca de {fmt(-(bt - bpt))} s; com quatro, custa {fmt(bt + bpt)} s, e 4×4 levou "
        f"{fmt(t['P4T4->P4T1']['ganho_mediano'])} vez o tempo de 4×1. Com 16 threads para 10 núcleos, 6 de desempenho "
        "e 4 de eficiência, o sistema alterna threads, parte cai nos núcleos lentos e o DDP espera o processo mais "
        "lento a cada soma de gradientes. Esses resultados valem para esta máquina, um Apple M2 Pro.")
    d.h("Próximo passo: medir na GPU com um fatorial")
    d.p("Nada a seguir foi medido. Na GPU, usaríamos um processo por placa, com a NCCL, a biblioteca da NVIDIA para "
        "somar gradientes, no lugar do Gloo, o mesmo particionamento dos dados e os dados já na memória da GPU, o "
        "equivalente à lição de T3. Como na CPU o efeito de um fator dependeu do outro, propomos cruzar quatro fatores, "
        "em 24 combinações, com 30 rodadas em ordem de Williams e 720 treinos.")
    d.tabela([["Fator", "Níveis", "Pergunta que responde"],
              ["GPUs", "1, 2 e 4", "quanto o treino escala com mais placas"],
              ["Lote", "global fixo em 128 ou 128 por GPU", "dividir o mesmo trabalho ou processar mais por passo"],
              ["Precisão", "fp32 ou bf16 mista", "quanto a precisão reduzida acelera, sem perder AP"],
              ["Tamanho da GRU", "64 ou 256 unidades", "se a comunicação deixa de dominar numa rede maior"]],
             [18, 32, 50], altura=16, alinhar_esquerda=3)
    d.p("As respostas seriam o tempo do laço, os exemplos por segundo, a fração do tempo gasta somando gradientes e a "
        "AP, que serve de controle, porque lote e precisão mudam a otimização. A aceleração seria S(p) = T(1) / T(p) e "
        "a eficiência, E(p) = S(p) / p. A interação entre GPUs e tamanho da GRU testa nossa principal suspeita: com 64 "
        "unidades, a comunicação entre placas pode custar mais do que o cálculo economizado. Em vários nós, os dados "
        "seriam particionados com cache local e o checkpoint iria para armazenamento compartilhado, testando falha e "
        "retomada.")
    d.fechar()


def modelos(d, res, ic_cen):
    A, B, amb = ic_cen["cenarios"]["A"], ic_cen["cenarios"]["B"], ic_cen["a_menos_b"]
    d.abrir("Resultados: modelo e síntese", "Só o LightGBM de 12 atributos, treinado sem o corte 120, superou a GRU "
            "com confiança",
            "Comparamos a GRU (M0) com três LightGBM em dois cenários de treino, sempre nos mesmos 4.000 pares de "
            "cliente e corte do teste.")
    d.p("M1 usa os 12 atributos de referência do case, como volume, valor e canal em 30 e 90 dias. M2 usa 231 "
        "atributos agregados em janelas de 5 a 60 dias e no histórico inteiro. M3 usa os atributos que o Boruta "
        "confirma como mais informativos que cópias embaralhadas deles: "
        f"{res['A']['boruta']['n_atributos']} no cenário A e {res['B']['boruta']['n_atributos']} no B. Cada LightGBM teve "
        "sua busca no Optuna, com 40 tentativas, ajustando nos cortes de treino anteriores e validando no último; o "
        "modelo final usa todos os cortes de treino. A GRU mantém os hiperparâmetros originais.")
    d.p("O cenário A segue o enunciado e treina com os cortes 60, 90 e 120. Mas o rótulo do corte 120 só fica completo "
        "no dia 171: quem previsse no dia 150 não o teria. O cenário B treina só com 60 e 90 e usa esse modelo sem "
        "retreino até o dia 180. A comparação com a GRU é pareada em cada cenário, e A − B mostra o efeito do corte 120.")
    nomes = {"gru": "M0  GRU", "dock12": "M1  12 atributos", "completo": "M2  completo", "boruta": "M3  Boruta"}
    linhas = [["Modelo", "A: AP", "A: diferença para a GRU", "B: AP", "B: diferença para a GRU", "A − B"]]
    for m in nomes:
        linha = [nomes[m]]
        for r in (A, B):
            g = r[m]["conjunta"]
            linha += [fmt(g["ap"], 3), "referência" if m == "gru" else dif_ic(g["delta_vs_gru"], g["delta_ic95"])]
        linha.append(sinal(amb[m]["delta"]))
        linhas.append(linha)
    d.tabela(linhas, [17, 8, 27, 8, 27, 13], altura=17)
    d.nota("AP nos 4.000 pares; o acaso vale a prevalência, de 9,6%. Entre parênteses, intervalos de 95% por bootstrap "
           "pareado de clientes, com 2.000 reamostragens.")
    d.p("No cenário A, os três LightGBM ficam acima da GRU, mas todos os intervalos incluem zero. No B, só o M1 supera "
        "a GRU com confiança; o completo empata e o Boruta fica abaixo, sem confiança. O Boruta é o que mais depende do "
        f"corte 120: perde {fmt(amb['boruta']['delta'], 3)} de AP sem ele (IC 95%: {fmt(amb['boruta']['ic95'][0], 3)} a "
        f"{fmt(amb['boruta']['ic95'][1], 3)}). Uma explicação plausível, não testada, está no gerador, que aumenta o risco "
        "de um perfil de clientes a partir do dia 120; o corte 120 é o único de treino com alvo depois disso.")
    d.p("A comparação tem limites. Os intervalos refletem só a variação do teste, com os modelos fixos; são seis comparações sem "
        "correção para testes múltiplos; e há só dois cortes de teste, de dados sintéticos. Com dados reais, a "
        "validação precisaria de mais datas, sempre treinando com rótulos já completos na data da previsão.")
    d.h("Síntese e recomendação")
    for n, frase in enumerate([
            "O preparo ficou 15,09 vezes mais rápido (IC 95%: 14,75–15,30), com dados idênticos.",
            "Ler os dados em memória reduziu o laço de treino em 44%, sem mudar pesos nem previsões.",
            "Na CPU, quatro processos com uma thread treinaram 2,19 vezes mais rápido que um processo.",
            "O LightGBM de 12 atributos, sem o corte 120, foi o único a superar a GRU com confiança."], 1):
        d.texto(M, d.y - 11, f"0{n}", 10, VERDE, "Helvetica-Bold")
        d.texto(M + 24, d.y - 11, frase, 9.4, MARINHO, limite=U - 24)
        d.y -= 16
    d.y -= 3
    d.p("Recomendamos adotar o preparo revisado e o treino T4, com quatro processos de uma thread nesta máquina, "
        "validar o LightGBM de 12 atributos em mais datas e medir a GPU com o fatorial proposto antes de decidir.")
    d.nota("André Carneiro  ·  linkedin.com/in/andrehcarneiro  ·  andrehcarneiro@gmail.com  ·  Dezembro de 2026. A Dock "
           "forneceu o gerador de dados e o código original. Usamos assistentes de IA (Grok Build e Claude) no "
           "planejamento, na revisão do código, nos testes, na execução, na análise e na redação. Todos os números vêm "
           "das execuções locais descritas aqui, com dados exclusivamente sintéticos.")
    d.fechar()


def montar():
    prep, tempos = ler("02_preparo/resultados/resumo.json"), ler("02_preparo/resultados/ic_tempos.json")["tempo_mediano_s"]
    ic_tr, esc, ic_esc = ler("03_treino/resultados/ic.json"), ler("04_escala/resultados/resumo.json"), ler("04_escala/resultados/ic.json")
    reg = ler("04_escala/resultados/regressao_linear.json")
    res, ic_cen = ler("05_challenger/resultados_cenarios/resumo.json"), ler("05_challenger/resultados_cenarios/ic.json")
    destaques = {"prep": prep["PALL"], "laco": ic_tr["treino_400"]["treino_s"]["R1->R4"],
                 "esc": ic_esc["escala_900"]["treino_s"]["P1T1->P4T1"]}
    saida = BytesIO()
    d = Relatorio(saida)
    contexto(d, destaques)
    preparo(d, prep, tempos)
    treino(d, medianas_treino(), ic_tr)
    escala(d, esc, ic_esc, reg)
    modelos(d, res, ic_cen)
    if d.c.getPageNumber() - 1 != PAGINAS:
        raise ValueError("O enunciado limita o relatório a 5 páginas")
    d.c.save()
    return saida.getvalue()


if __name__ == "__main__":
    DESTINO.write_bytes(montar())
    print(DESTINO, f"{PAGINAS} páginas")
