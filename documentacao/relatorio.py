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
DESTINO = RAIZ / "entrega/relatorio.pdf"
PAGINAS = 7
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
        self.c.setAuthor("Case técnico 02, Dock")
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
        self.paragrafo(titulo, 20, 24, MARINHO, "Times-Bold", 8)
        self.paragrafo(abertura, 11, 15, VERDE, depois=8)

    def fechar(self):
        if self.y < 50:
            raise ValueError(f"Página {self.c.getPageNumber()}: texto invadiu o rodapé (y = {self.y:.1f})")
        self.faixa(M, 45, U, 0.7, LINHA)
        self.texto(M, 30, "Case 02 da Dock  ·  Treino em escala e dados", 8.5, CINZA)
        self.texto(L - M, 30, "Dados sintéticos", 8.5, CINZA, direita=True)
        self.c.showPage()

    def h(self, titulo):
        self.y -= 4
        self.texto(M, self.y - 13, titulo, 12.5, MARINHO, "Helvetica-Bold")
        self.y -= 21

    def p(self, texto):
        self.paragrafo(texto, 10.5, 14.2, MARINHO)

    def nota(self, texto):
        self.paragrafo(texto, 8.8, 11.6, CINZA, depois=7)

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
                self.texto(x + 7 if esquerda else x + w - 7, self.y + altura / 2 - 3.2, v, 9 if i else 9.2,
                           "#FFFFFF" if not i else MARINHO, "Helvetica-Bold" if not i else "Helvetica",
                           not esquerda, w - 14)
                x += w
        self.faixa(M, self.y, U, 0.6, LINHA)
        self.y -= 8


# ---------- pages ----------

def contexto(d, r):
    d.abrir("Contexto e objetivos", "Previsão de fraude por cliente, com treino distribuído em CPU",
            "A Dock forneceu um pipeline de previsão de fraude e pediu um diagnóstico, com melhorias propostas "
            "ou implementadas. Este relatório acompanha a apresentação: contexto, metodologia, dados, resultados "
            "de cada etapa e próximos passos.")
    d.h("O pipeline recebido")
    d.p("O gerador de dados sintéticos produz 252.831 transações de 2.000 clientes ao longo de 240 dias, com a "
        "fraude marcada em cada transação e a data em que ela foi confirmada. O preparo transforma o histórico "
        "de cada cliente em sequências de até 64 transações por dia de corte. O treino usa uma rede recorrente "
        "GRU, que lê as transações em ordem, com DDP (distributed data parallel) em dois processos de CPU: cada "
        "processo calcula gradientes sobre parte dos dados, e eles são somados. A avaliação usa a average "
        "precision (AP), que mede a qualidade do ranking de risco; um ranking ao acaso vale a prevalência.")
    d.h("O problema de previsão")
    d.p("Em cada dia de corte c, a pergunta é se o cliente terá ao menos uma fraude nos 30 dias seguintes. Como "
        "a confirmação de uma fraude leva até 21 dias, o rótulo de um corte só fica completo em c + 51. Os cortes "
        "60, 90 e 120 formam o treino e os cortes 150 e 180, o teste, com prevalência de 8,3% a 10,1% por corte. "
        "Esse atraso do rótulo volta a importar na comparação de modelos.")
    d.h("O que o case pediu e o que fizemos")
    d.tabela([["Tarefa do case", "O que fizemos"],
              ["1   Estabelecer um baseline", "rodamos o original sem alterações e uma versão de controle medida"],
              ["2   Identificar os gargalos", "laço por exemplo no preparo, um arquivo lido por exemplo no treino"],
              ["3   Implementar as correções", "preparo revisado, divisão dos dados, leitura em memória, checkpoint"],
              ["4   Comparar com evidência", "1.900 execuções pareadas com IC 95% e um modelo tabular alternativo"],
              ["5   Adaptar para GPUs e nós", "proposta com um processo por GPU e um protocolo para medir a escala"]],
             [31, 69], altura=19, alinhar_esquerda=2)
    d.h("Em resumo")
    prep, laco, esc = r["prep"], r["laco"], r["esc"]
    d.p(f"O preparo ficou {fmt(prep['ganho_mediano'])} vezes mais rápido (IC 95%: {faixa_ic(prep['ic95'])}) e gera "
        f"exatamente os mesmos dados. No treino, ler os dados em memória reduziu o laço em 44% "
        f"({vezes(laco['ganho_mediano'])}; IC 95%: {faixa_ic(laco['ic95'])}), sem mudar pesos nem previsões, e o "
        f"checkpoint completo passou a permitir retomar o treino sem custo de tempo. Nesta CPU, quatro processos "
        f"com uma thread cada treinaram {fmt(esc['ganho_mediano'])} vezes mais rápido que um processo. Um "
        "LightGBM é um candidato a testar, mas sua vantagem depende do rótulo do corte 120: sem ele, só a versão "
        "com 12 atributos superou a GRU.")
    d.p("Recomendamos adotar o preparo revisado e a versão final do treino, com quatro processos de uma thread "
        "nesta máquina. Antes de adotar GPUs ou outro modelo, a recomendação é medir da mesma forma.")
    d.fechar()


def metodologia(d, cliente):
    d.abrir("Metodologia e dados", "Experimentos pareados em cada etapa do pipeline",
            "Cada etapa foi estudada mudando uma coisa por vez e comparando cada versão com a anterior na mesma "
            "rodada, sempre com os mesmos dados.")
    d.h("Como cada comparação foi feita")
    d.p("Os dados ficaram fixos em todas as execuções. Cada versão acrescenta uma única mudança, o que permite "
        "atribuir o ganho a ela. As versões rodam em sequência dentro de cada rodada, e o ganho é a mediana das "
        "razões entre os tempos medidos na mesma rodada. A ordem segue quadrados de Williams, em que cada versão "
        "roda antes de cada outra o mesmo número de vezes; isso dilui efeitos de cache e do aquecimento do "
        "processador, que deixa a máquina mais lenta depois de muitas execuções seguidas. Os intervalos de "
        "confiança de 95% vêm de bootstrap em blocos de rodadas vizinhas, com 10.000 reamostragens; nos modelos, "
        "o bootstrap sorteia clientes. Antes de comparar tempos, conferimos que as versões produziam os mesmos "
        "dados e os mesmos pesos.")
    d.tabela([["Etapa", "O que variou", "Execuções"],
              ["Preparo", "6 versões, 100 rodadas", "600"],
              ["Treino", "4 versões, 100 sementes", "400"],
              ["Escala", "3 números de processos × 3 de threads, 100 rodadas", "900"],
              ["Modelo", "GRU contra três LightGBM, em dois cenários de treino", "mesmo teste"]],
             [16, 64, 20], altura=18, alinhar_esquerda=2)
    d.h("Um exemplo por cliente e dia de corte")
    d.p("Cada cliente gera um exemplo por dia de corte: o histórico até ali e a pergunta sobre os 30 dias "
        "seguintes. O cliente 52, com 122 transações em 240 dias, mostra como isso funciona. Ele teve uma compra "
        "fraudulenta de R$ 68,42 no dia 149,73, confirmada no dia 163,58.")
    linhas = [["Corte", "Histórico", "Transações", "Alvo", "y", "Completo em", "Fraude do dia 149,73", "Uso"]]
    linhas += cliente
    d.tabela(linhas, [8, 13, 13, 11, 4, 17, 23, 11], destaque=3, altura=17, alinhar_esquerda=8)
    d.p("No corte 120, a fraude ainda não aconteceu, mas cai na janela do alvo e torna o exemplo positivo. No "
        "corte 150 ela já está no histórico, mas como fraude desconhecida, porque a confirmação só chega depois. "
        "No corte 180 ela aparece confirmada. Treino e teste se separam pelo tempo, e não pelo cliente: os mesmos "
        "2.000 clientes aparecem nos cinco cortes.")
    d.h("O que a GRU recebe")
    d.p("Entram as 64 transações mais recentes até o corte, de qualquer data; com menos, o restante é preenchido "
        "com zeros, que a rede ignora. Cada transação traz cinco features: o log do valor, padronizado com média e "
        "desvio do período de treino; o canal; a categoria do estabelecimento (MCC, merchant category code) "
        "dividida por 60; o log de um mais o intervalo em dias desde a transação anterior, que comprime os "
        "intervalos longos; e a fraude conhecida, que vale 1 só se a confirmação chegou até o corte. O "
        "identificador do cliente, o estabelecimento e atributos fixos do cliente não entram: o perfil aparece "
        "apenas pelas transações.")
    d.fechar()


def preparo(d, resumo, tempos):
    pall = resumo["PALL"]
    d.abrir("Resultados: preparo", "O preparo ficou 15 vezes mais rápido, sem mudar os dados",
            f"A revisão completa reduziu o tempo mediano do preparo de {fmt(tempos['P0']['mediana'])} s para "
            f"{fmt(tempos['PALL']['mediana'])} s, um ganho de {fmt(pall['ganho_mediano'])} vezes (IC 95%: "
            f"{faixa_ic(pall['ic95'])}), e foi mais rápida em todas as 100 rodadas. Os tensores gerados são "
            "idênticos aos do original.")
    d.h("O que mudou")
    d.p("O código original percorria o histórico de cada cliente a cada corte, recalculava as transformações em "
        "cada janela e gravava um arquivo por exemplo, mais de 10 mil arquivos. Testamos quatro mudanças sobre "
        "essa versão, chamada P0, cada uma sozinha, e depois as quatro juntas.")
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
    d.tabela(linhas, [9, 22, 11, 22, 22, 14], destaque=6, altura=20, alinhar_esquerda=3, barras=(2, barras))
    d.nota("Entre parênteses, intervalos de 95%. Barras a partir de zero, proporcionais ao tempo mediano. O ganho é a mediana das 100 razões entre o tempo "
           "de P0 e o da versão na mesma rodada, e não a razão entre as medianas; a última coluna conta as rodadas "
           "em que a versão venceu P0. Intervalos por bootstrap circular em blocos de seis rodadas.")
    d.h("Gravar em blocos foi o que mais pesou")
    d.p(f"Sozinha, a gravação em quatro arquivos, em vez de um por exemplo, rendeu {fmt(resumo['PD']['ganho_mediano'])} "
        f"vez. O pré-cálculo das transformações rendeu {fmt(resumo['PA']['ganho_mediano'])} vez e a busca binária, "
        f"que acha o fim do histórico no corte sem percorrê-lo inteiro, {fmt(resumo['PB']['ganho_mediano'])} vez. "
        "Reservar a memória do tensor antes do laço não mudou o tempo: o intervalo inclui 1 e a versão venceu em "
        f"{resumo['PC']['mais_rapida']} das 100 rodadas, além de elevar um pouco o pico de memória.")
    d.p("A fórmula das cinco features não muda. O intervalo entre transações e a fraude confirmada continuam "
        "calculados a cada corte, como no original, porque dependem da data do corte.")
    d.h("Juntas, as mudanças rendem muito mais do que separadas")
    d.p("O ganho conjunto, de 15 vezes, é bem maior do que a combinação dos ganhos isolados. Isso sugere que as "
        "mudanças interagem: removido um gargalo, o seguinte passa a dominar o tempo. A revisão completa também "
        "troca cópias de tabelas por fatias de arrays, o que não está em nenhuma das quatro versões isoladas. Um "
        "fatorial que ligasse e desligasse as quatro mudanças, em 16 combinações, mediria essas interações. Ele "
        "foi proposto, mas não executado.")
    d.fechar()


def treino(d, med, ic_tr):
    t, c, ap = ic_tr["treino_400"]["treino_s"], ic_tr["treino_400"]["tempo_s"], ic_tr["treino_400_ap"]
    d.abrir("Resultados: treino", "Ler os dados em memória reduziu o laço de treino em 44%, e o checkpoint "
            "completo não custou tempo",
            f"Da versão de controle (T1) à versão final (T4), o laço de treino ficou {fmt(t['R1->R4']['ganho_mediano'])} "
            f"vez mais rápido (IC 95%: {faixa_ic(t['R1->R4']['ic95'])}) e o comando inteiro, "
            f"{fmt(c['R1->R4']['ganho_mediano'])} vez. A qualidade do modelo não mudou.")
    d.h("O que medimos")
    d.p("Chamamos de laço de treino os 300 passos repetidos: ler um lote de 64 exemplos, calcular a perda, "
        "sincronizar os gradientes entre os dois processos, atualizar os pesos e gravar o checkpoint a cada 50 "
        "passos. Vale o tempo do processo mais lento, sem a inicialização e sem a avaliação. Para cada semente de "
        "1 a 100, rodamos as quatro versões do zero, em ordem balanceada. A rede, a perda e o otimizador Adam são "
        "os do código original.")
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
    d.tabela(linhas, [17, 37, 10, 22, 14], destaque=5, altura=19, alinhar_esquerda=2)
    d.nota(f"Medianas em 100 sementes; entre parênteses, intervalos de 95%. Cada ganho compara a versão com a anterior na mesma semente. Comando inteiro, "
           f"com inicialização e avaliação: {fmt(med['R1']['tempo_s'])} s em T1 e {fmt(med['R4']['tempo_s'])} s em T4.")
    d.h("T2 corrige, mas não acelera")
    d.p("No original, os dois processos embaralhavam e liam a base inteira: 12.000 leituras para 6.000 exemplos em "
        "cada época. O DDP somava gradientes calculados sobre os mesmos dados. Com o DistributedSampler do PyTorch, "
        "cada processo passa a receber uma metade diferente a cada época. Como o número de passos é fixo, o tempo "
        "não muda; a mudança é de correção.")
    d.h("T3 acelera")
    d.p("O original abria um arquivo por exemplo, 64 a cada lote. Em T3, cada processo carrega uma única vez os "
        "blocos gerados pelo novo preparo e monta cada lote selecionando as linhas pelo índice. A leitura acumulada "
        "do processo caiu de 4,7 s para 0,01 s, e daí vem quase todo o ganho.")
    d.h("T4 permite retomar, sem custo de tempo")
    d.p("O original salvava só os pesos, o que não permite continuar um treino interrompido do ponto exato. T4 "
        "grava também o estado do Adam, o passo, as sementes dos geradores aleatórios e a posição nos lotes, "
        "escrevendo primeiro um arquivo temporário e só então substituindo o anterior. Interrompido no passo 150 e "
        "retomado, o treino terminou idêntico ao contínuo em pesos, previsões, estado do Adam e ordem dos lotes.")
    d.p(f"A qualidade não mudou: a AP média nas 100 sementes foi de {fmt(med['R1']['ap'], 4)} em T1 e "
        f"{fmt(med['R4']['ap'], 4)} em T4, uma diferença de {sinal(ap['media'], 4)} (IC 95%: "
        f"{sinal(ap['ic95'][0], 4)} a {sinal(ap['ic95'][1], 4)}). T2, T3 e T4 produziram pesos idênticos em cada semente.")
    d.fechar()


def escala(d, esc, ic_esc, reg):
    t, c = ic_esc["escala_900"]["treino_s"], ic_esc["escala_900"]["tempo_s"]
    med = esc["medianas_e_extremos_ap"]
    b0, bp, bt, bpt = reg["coeficiente"]
    d.abrir("Resultados: escala", "Quatro processos com uma thread cada foram a melhor configuração",
            f"Com quatro processos de uma thread, o laço ficou {fmt(t['P1T1->P4T1']['ganho_mediano'])} vezes mais "
            f"rápido que com um processo (IC 95%: {faixa_ic(t['P1T1->P4T1']['ic95'])}), e o comando inteiro, "
            f"{fmt(c['P1T1->P4T1']['ganho_mediano'])} vez. Acrescentar threads a esses quatro processos piorou o tempo.")
    d.h("Delineamento")
    d.p("Cruzamos 1, 2 e 4 processos com 1, 2 e 4 threads por processo. Cada combinação é um treino T4 completo, "
        "com 300 passos, os mesmos 38.304 exemplos e um lote de 128 exemplos dividido entre os processos. As nove "
        "combinações rodaram em sequência em cada uma das 100 rodadas, em ordem de Williams, num total de 900 "
        "treinos. Escrevemos 4×1 para quatro processos com uma thread cada.")
    d.h("Laço mediano, em segundos")
    linhas = [["", "1 thread", "2 threads", "4 threads"]]
    for p in (1, 2, 4):
        linhas.append([f"{p} processo" + ("s" if p > 1 else ""), *[fmt(med[f"P{p}T{q}"]["treino_s"]) for q in (1, 2, 4)]])
    d.tabela(linhas, [31, 23, 23, 23], altura=18)
    d.p(f"O efeito das threads depende do número de processos. Uma regressão linear com os níveis codificados em −1, "
        f"0 e +1 resume isso: laço = {fmt(b0)} − {fmt(-bp)}·P + {fmt(bt)}·T + {fmt(bpt)}·P·T, com R² de "
        f"{fmt(reg['r2'])}. Com um processo, cada degrau de threads economiza cerca de {fmt(-(bt - bpt))} s; com "
        f"quatro, custa {fmt(bt + bpt)} s.")
    linhas = [["Contraste no laço", "Ganho (IC 95%)", "Mais rápida"]]
    for par, rotulo in (("P1T1->P4T1", "1×1 → 4×1"), ("P2T1->P4T1", "2×1 → 4×1"),
                        ("P1T2->P2T1", "1×2 → 2×1, com as mesmas duas threads"), ("P4T1->P4T4", "4×1 → 4×4")):
        linhas.append([rotulo, f"{vezes(t[par]['ganho_mediano'])} ({faixa_ic(t[par]['ic95'])})",
                       f"{t[par]['mais_rapida']} de 100"])
    d.tabela(linhas, [48, 32, 20], altura=18)
    d.nota(f"Ganho: mediana das razões entre os tempos na mesma rodada, com IC por bootstrap em blocos de 18 rodadas. "
           f"Abaixo de 1, a segunda configuração é mais lenta: 4×4 levou cerca de "
           f"{fmt(t['P4T4->P4T1']['ganho_mediano'])} vez o tempo de 4×1.")
    d.h("Por que mais threads não ajudaram")
    d.p("Com o mesmo total de duas threads, dividir o trabalho em dois processos de uma thread reduziu o laço em 42% "
        "em relação a um processo com duas. Já em 4×4 há 16 threads para os 10 núcleos do processador, 6 de "
        "desempenho e 4 de eficiência: o sistema passa a alternar threads, parte delas cai nos núcleos mais lentos, "
        "e o DDP espera o processo mais lento a cada soma de gradientes. Além disso, a GRU de 64 unidades é pequena, "
        "e dividir cada conta entre threads custa mais em coordenação do que economiza. Esses resultados valem para "
        "esta máquina, um Apple M2 Pro, e para estes três níveis.")
    d.fechar()


def modelos(d, res, ic_cen):
    A, B, amb = ic_cen["cenarios"]["A"], ic_cen["cenarios"]["B"], ic_cen["a_menos_b"]
    d.abrir("Resultados: modelo", "Sem o rótulo do corte 120, só o LightGBM de 12 atributos supera a GRU",
            "Comparamos a GRU com três modelos LightGBM em dois cenários de treino, com o mesmo teste. Com o corte "
            "120 no treino, os modelos com mais atributos superam a GRU; sem ele, só o de 12 atributos.")
    d.h("Os quatro modelos")
    d.p("M0 é a GRU na versão T4, com os hiperparâmetros do código original. Os três LightGBM resumem o histórico "
        "em atributos agregados. M1 usa os 12 atributos de referência do case, como volume, valor e canal em 30 e "
        "90 dias e totais do histórico. M2 usa 231 atributos em janelas de 5 a 60 dias e no histórico inteiro. M3 "
        f"usa só os atributos que o Boruta confirma como mais informativos que cópias embaralhadas deles: "
        f"{res['A']['boruta']['n_atributos']} no cenário A e {res['B']['boruta']['n_atributos']} no B. Todos os "
        "atributos usam apenas transações e confirmações até o corte. Cada LightGBM teve sua própria busca de "
        "hiperparâmetros no Optuna, com 40 tentativas: ajusta no corte 60, escolhe pela AP no último corte de "
        "treino e, depois, treina o modelo final em todos os cortes de treino do cenário.")
    d.h("Dois cenários de treino, o mesmo teste")
    d.p("O cenário A segue o enunciado e treina com os cortes 60, 90 e 120. Mas o rótulo do corte 120 só fica "
        "completo no dia 171: quem fosse prever no dia 150 ainda não o teria. O cenário B treina apenas com os "
        "cortes 60 e 90, o que já se sabia no dia 150, e usa esse modelo sem retreino até o dia 180. Os dois "
        "cenários pontuam os mesmos 4.000 pares de cliente e corte, nos cortes 150 e 180. Assim, a comparação com a "
        "GRU é pareada dentro de cada cenário, e a diferença entre os cenários mostra o efeito do corte 120.")
    nomes = {"gru": "M0  GRU", "dock12": "M1  12 atributos", "completo": "M2  completo", "boruta": "M3  Boruta"}
    linhas = [["Modelo", "A: AP", "A: diferença para a GRU", "B: AP", "B: diferença para a GRU"]]
    for m in nomes:
        linha = [nomes[m]]
        for r in (A, B):
            g = r[m]["conjunta"]
            linha += [fmt(g["ap"], 3), "referência" if m == "gru" else dif_ic(g["delta_vs_gru"], g["delta_ic95"])]
        linhas.append(linha)
    d.tabela(linhas, [20, 10, 30, 10, 30], altura=19)
    d.nota("AP nos 4.000 pares; o acaso vale a prevalência, de 9,6%. Entre parênteses, o intervalo de 95% da diferença "
           "para a GRU do mesmo cenário, por bootstrap pareado de clientes com 2.000 reamostragens.")
    d.h("Como ler")
    d.p("No cenário A, o completo e o Boruta superam a GRU com intervalos acima de zero; o completo chega a 3,0 vezes "
        "a prevalência, contra 2,6 da GRU. No cenário B, só o M1 supera a GRU com confiança, o completo empata e o "
        "Boruta fica abaixo, embora sem confiança. Quem mais perde sem o corte 120 são os modelos com mais "
        f"atributos: a AP do Boruta cai {fmt(amb['boruta']['delta'], 3)} e a do completo, "
        f"{fmt(amb['completo']['delta'], 3)}, enquanto na GRU e no M1 a diferença entre os cenários é pequena e incerta.")
    d.p("Uma explicação plausível, que não testamos, está no próprio gerador: ele aumenta o risco de fraude de um dos "
        "perfis de cliente a partir do dia 120, e o corte 120 é o único de treino cujo alvo cai depois dessa "
        "mudança. Os intervalos refletem só a variação da amostra de teste, com os modelos fixos, e são seis "
        "comparações sem correção para testes múltiplos, com alguns limites perto de zero.")
    d.fechar()


def proximos(d):
    d.abrir("Próximos passos e síntese", "Na GPU, repetiríamos o mesmo cuidado: medir antes de adotar",
            "Nada nesta parte foi medido. A proposta segue a lógica das baterias em CPU: uma mudança por vez, "
            "comparações pareadas e intervalos de confiança.")
    d.h("Em uma máquina com várias GPUs")
    d.p("Um processo por GPU, com a NCCL, a biblioteca da NVIDIA para somar gradientes entre placas, no lugar do "
        "Gloo, e o mesmo particionamento dos dados entre processos. Mediríamos 1, 2 e 4 GPUs com o mesmo lote "
        "global, a partir do tempo do processo mais lento, calculando a aceleração S(p) = T(1) / T(p) e a "
        "eficiência E(p) = S(p) / p.")
    d.h("Em vários nós")
    d.p("Dados particionados com cache local em cada nó e checkpoint em armazenamento compartilhado, testando falha "
        "e retomada. Hoje a retomada exige a mesma topologia, ou seja, o mesmo número de processos.")
    d.h("Pontos de atenção")
    d.p("Uma GRU de 64 unidades é pequena, e a comunicação entre placas pode custar mais do que o cálculo "
        "economizado. Também ficaram em aberto o fatorial das quatro mudanças do preparo e, com dados reais, a "
        "validação dos modelos em mais datas, sempre treinando só com rótulos já completos na data da previsão.")
    d.h("Síntese")
    for n, frase in enumerate([
            "O preparo ficou 15,09 vezes mais rápido (IC 95%: 14,75–15,30), com dados idênticos.",
            "Ler os dados em memória reduziu o laço de treino em 44%, sem mudar pesos nem previsões.",
            "Na CPU, quatro processos com uma thread treinaram 2,19 vezes mais rápido que um processo.",
            "O LightGBM é um candidato a testar: sem o corte 120, só o de 12 atributos superou a GRU."], 1):
        d.y -= 2
        d.texto(M, d.y - 13, f"0{n}", 12, VERDE, "Helvetica-Bold")
        d.texto(M + 30, d.y - 13, frase, 10.5, MARINHO, limite=U - 30)
        d.y -= 22
    d.y -= 6
    d.nota("Sobre a autoria. A Dock forneceu o gerador de dados e o código original. Usamos assistentes de IA (Grok "
           "Build e Claude) no planejamento, na revisão do código, nos testes, na execução, na análise e na redação. "
           "Todos os números vêm das execuções locais descritas aqui, com dados exclusivamente sintéticos.")
    d.fechar()


CLIENTE_52 = [
    ["60", "0,5 a 57,1", "25 de 25", "60 a 90", "0", "dia 111", "ainda não ocorreu", "treino"],
    ["90", "0,5 a 89,1", "48 de 48", "90 a 120", "0", "dia 141", "ainda não ocorreu", "treino"],
    ["120", "14,8 a 119,2", "64 de 71", "120 a 150", "1", "dia 171", "dentro do alvo", "treino"],
    ["150", "50,6 a 149,7", "64 de 83", "150 a 180", "0", "dia 201", "no histórico, pendente", "teste"],
    ["180", "81,5 a 179,8", "64 de 102", "180 a 210", "0", "dia 231", "no histórico, confirmada", "teste"],
]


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
    metodologia(d, CLIENTE_52)
    preparo(d, prep, tempos)
    treino(d, medianas_treino(), ic_tr)
    escala(d, esc, ic_esc, reg)
    modelos(d, res, ic_cen)
    proximos(d)
    d.c.save()
    return saida.getvalue()


if __name__ == "__main__":
    DESTINO.write_bytes(montar())
    print(DESTINO, f"{PAGINAS} páginas")
