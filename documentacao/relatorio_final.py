"""Relatório do case 02. Não executa experimentos nem lê resultados parciais.

Na raiz: python -B documentacao/relatorio_final.py
As interpretações referem-se às baterias publicadas, não a novas réplicas.
Somente as seções de escala e de modelos tabulares usam sintese.json.
"""
import csv
import json
from io import BytesIO
from pathlib import Path
from statistics import mean, median
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


RAIZ = Path(__file__).resolve().parents[1]
ENTREGA = RAIZ / "entrega"
RESULTADOS = {
    "metricas.json": RAIZ / "estudo/01_revisao/resultados/metricas.json",
    "ablacao/resumo.json": RAIZ / "estudo/02_preparo/resultados/resumo.json",
    "sintese.json": ENTREGA / "sintese.json",
    "treino_400/medicoes.csv": RAIZ / "estudo/03_treino/resultados/medicoes.csv",
}
QA = RAIZ / "runs/qa_relatorio"
L, A = A4
M = 42
U = L - 2 * M
MARINHO, VERDE, CINZA = "#132F43", "#006C63", "#435C6B"
GELO, MENTA, LINHA = "#F1F5F7", "#E2F3ED", "#CEDCE0"


def fmt(x, casas=2):
    return f"{x:,.{casas}f}".translate(str.maketrans(",.", ".,"))


def ler(nome):
    return json.loads(RESULTADOS[nome].read_text(encoding="utf-8"))


def treinos():
    """O CSV pode estar publicado ou ainda na pasta local de experimentos."""
    arquivo = RESULTADOS["treino_400/medicoes.csv"]
    if not arquivo.exists():
        arquivo = RAIZ / "runs/treino_400/medicoes.csv"
    grupos = {v: {} for v in ("R1", "R2", "R3", "R4")}
    with arquivo.open(encoding="utf-8", newline="") as f:
        for linha in csv.DictReader(f):
            grupo = grupos[linha["versao"]]
            s = int(linha["seed_treino"])
            if s in grupo or int(linha["exemplos"]) != 38304:
                raise ValueError(f"Medição inválida: {arquivo}, semente {s}")
            grupo[s] = linha
    if any(set(g) != set(range(1, 101)) for g in grupos.values()):
        raise ValueError(f"Bateria incompleta: {arquivo}")
    return {
        v: {campo: (mean if campo == "ap" else median)(float(r[campo]) for r in g.values())
            for campo in ("treino_s", "tempo_s", "exemplos_s", "cpu_media_pct", "rss_pico_mib", "ap")}
        for v, g in grupos.items()
    }


class Relatorio:
    def __init__(self, saida):
        self.c = Canvas(saida, pagesize=A4)
        self.c.setTitle("Previsão de fraude com GRU | Treino em escala e dados")
        self.c.setAuthor("Case técnico 02 | Dock")
        self.c.setCreator("documentacao/relatorio_final.py | ReportLab")
        self.c.setSubject("Preparo, treino distribuído, validade temporal e escala em CPU")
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

    def abrir(self, tema, titulo, resumo):
        n = self.c.getPageNumber()
        self.c.bookmarkPage(tema)
        self.c.addOutlineEntry(titulo, tema)
        self.faixa(M, A - 31, U, 1, LINHA)
        self.faixa(M, A - 31, n * U / 5, 2.5, VERDE)
        self.texto(M, A - 50, "DOCK     /     CASE 02     /     " + tema.upper(), 9, VERDE, "Helvetica-Bold")
        self.texto(L - M, A - 50, f"0{n}   /   05", 9, CINZA, "Helvetica-Bold", True)
        self.texto(M, A - 87, titulo, 26, MARINHO, "Times-Bold")
        self.y = A - 100
        self.p(resumo, 11.7, 15.7, VERDE, 12)

    def fechar(self, fonte):
        if self.y < 49:
            raise ValueError(f"Página {self.c.getPageNumber()}: rodapé invadido (y = {self.y:.1f})")
        self.faixa(M, 45, U, 0.7, LINHA)
        self.texto(M, 29, fonte, 8.5, CINZA, limite=U - 89)
        self.texto(L - M, 29, "DADOS SINTÉTICOS", 8, VERDE, "Helvetica-Bold", True)
        self.c.showPage()

    def h(self, titulo):
        self.texto(M, self.y - 17, titulo, 13.2, MARINHO, "Helvetica-Bold")
        self.y -= 25

    def p(self, texto, corpo=11, altura=15, cor=MARINHO, depois=8):
        p = Paragraph(texto, ParagraphStyle("p", fontName="Helvetica", fontSize=corpo,
                                            leading=altura, textColor=HexColor(cor)))
        _, h = p.wrap(U, A)
        p.drawOn(self.c, M, self.y - h)
        self.y -= h + depois

    def nota(self, texto):
        self.p(texto, 9.4, 12.5, CINZA)

    def tabela(self, linhas, larguras, destaque=None, altura=23, barras=None):
        """Larguras em porcentagem. As barras de tempo têm origem comum em zero."""
        if sum(larguras) != 100:
            raise ValueError(larguras)
        for i, linha in enumerate(linhas):
            self.y -= altura
            fundo = MARINHO if not i else MENTA if i == destaque else GELO if i % 2 else "#FFFFFF"
            self.faixa(M, self.y, U, altura, fundo)
            x = M
            for j, (v, pct) in enumerate(zip(linha, larguras, strict=True)):
                w = pct * U / 100
                if barras and i and j == 1:
                    self.faixa(x + 6, self.y + altura/2 - 3, (w - 12) * barras[i-1] / max(barras),
                               6, VERDE if i == destaque else "#7999A7")
                self.texto(x + (w-7 if j else 7), self.y + altura/2 - 3.3, v, 9.4 if not i else 9.8,
                           "#FFFFFF" if not i else VERDE if i == destaque else MARINHO,
                           "Helvetica-Bold" if i in (0, destaque) else "Helvetica", bool(j), w-14)
                x += w
        self.faixa(M, self.y, U, 0.6, LINHA)
        self.y -= 9

    def numeros(self, itens):
        self.faixa(M, self.y - 69, U, 69, GELO)
        for j, (numero, titulo, legenda) in enumerate(itens):
            x = M + j * U / 3
            if j:
                self.faixa(x, self.y - 57, 0.8, 45, LINHA)
            self.texto(x + 12, self.y - 25, numero, 19, VERDE, "Helvetica-Bold")
            self.texto(x + 12, self.y - 42, titulo, 10, MARINHO, "Helvetica-Bold")
            self.texto(x + 12, self.y - 56, legenda, 9, CINZA)
        self.y -= 80


def decisao(d, v1, preparo):
    m, r = v1["execucoes"], v1["resumo"]
    d.abrir("Decisão", "Previsão de fraude com GRU em CPU",
            "<b>Recomendação: adotar o preparo em blocos e o treino R4.</b> A revisão corrige "
            "a distribuição dos exemplos, permite retomar o treino e reduz o tempo de execução. "
            "Não demonstramos melhora na ordenação de risco da GRU.")
    d.numeros([(fmt(preparo["PALL"]["ganho_mediano"]) + "×", "Aceleração do preparo", "100 pares  ·  P0 e PALL"),
               ("44,27%", "Menos tempo no laço", "100 sementes  ·  R1 e R4"),
               ("34,09%", "Menos tempo no comando", "100 sementes  ·  R1 e R4")])
    d.h("O que a rede prevê")
    d.p("Para cada entidade ativa no dia <i>c</i>, o alvo indica ao menos uma fraude em "
        "<b>(c, c + 30]</b>. O gerador fornecido, com semente 0, produziu 252.831 transações "
        "de 2.000 entidades em 240 dias. As mesmas entidades aparecem nos cinco cortes: "
        "6.000 pares de treino (60, 90 e 120) e 4.000 de teste (150 e 180).")
    d.p("A rede recorrente (GRU) recebe até 64 eventos recentes por corte. Cada evento traz cinco "
        "atributos: log do valor com padronização ajustada no treino, canal, MCC/60, log(1 + intervalo "
        "em dias) e indicador de fraude já confirmada. O comprimento real permite ignorar os zeros "
        "de preenchimento.")
    d.h("V1   /   Do gerador à avaliação, uma execução por versão")
    linhas = [["Etapa", "Original intacto", "Revisão", "Ganho"]]
    for titulo, a, b in [("Geração compartilhada (s)", "geracao", "geracao"),
                         ("Preparo (s)", "preparo_original", "preparo"),
                         ("Comando de treino (s)", "R0", "R4")]:
        x, y = m[a]["tempo_s"], m[b]["tempo_s"]
        linhas.append([titulo, fmt(x), fmt(y), fmt(x/y) + "×"])
    linhas += [["Total (s)", fmt(r["original_s"]), fmt(r["revisado_s"]), fmt(r["aceleracao_total"]) + "×"],
               ["Average Precision (AP) oficial", fmt(m["R0"]["ap"], 4), fmt(m["R4"]["ap"], 4), "—"]]
    d.tabela(linhas, [40, 24, 18, 18], 4)
    d.nota("R0 é o programa recebido. Não há semente de treino registrada nem cronômetro interno em R0. "
           "R4 usa a semente 11. O comando inclui inicialização, treino, avaliação e encerramento. "
           "Os totais usam os tempos sem arredondamento. Cache e temperatura podem variar.")
    d.h("Como interpretar os ganhos")
    d.p("A V1 mede o fluxo completo, mas não separa causas. Por isso, com os dados fixos, comparamos "
        "seis preparos em 600 execuções e quatro versões de treino em 400 execuções. Os destaques "
        "acima são medianas pareadas dessas duas baterias. Não se multiplicam ganhos de etapas "
        "sequenciais, e o comando já inclui o laço.")
    d.p("<b>Ressalva temporal.</b> A avaliação oficial é retrospectiva. No dia 150, parte dos "
        "rótulos de treino ainda não estava disponível. A página 4 separa a comparação de sistemas "
        "da simulação de uma decisão naquela data.")
    d.nota("<b>Ambiente:</b> Apple M2 Pro, 10 núcleos, 16 GiB, macOS ARM64, Python 3.12, PyTorch com "
           "Gloo. Dados exclusivamente sintéticos. Comandos e dependências: README e requirements.lock.")
    d.fechar("Referência: entrega/metricas.json   ·   Detalhes das baterias nas páginas 2 e 3.")


def preparo(d, dados):
    d.abrir("Preparo", "O custo de gravar 10.000 arquivos",
            "A escrita em blocos trouxe o maior ganho isolado. A revisão completa reduziu o tempo "
            "mediano de <b>11,657 s para 0,775 s</b> e preservou as 10.000 amostras oficiais.")
    d.h("O que mudou entre os eventos e os tensores")
    d.p("O original filtrava o histórico ordenado e copiava uma tabela por amostra. Na revisão, "
        "uma busca binária localiza o último evento até o corte, inclusive. A busca passa de linear "
        "a logarítmica no tamanho do histórico; ainda copiamos até 64 eventos por janela.")
    d.p("Pré-calculamos valor, canal e MCC. Recalculamos o intervalo e a confirmação por janela. "
        "Em vez de um .npz por par, gravamos quatro arquivos: tensor, comprimentos, índice com "
        "alvos e metadados. "
        "A comparação exata com o original cobriu índices, tensores, comprimentos, alvos e máscaras.")
    d.h("600 medições   /   Quatro mudanças isoladas e a revisão completa")
    linhas = [["Implementação", "Tempo", "Mediana (s)", "Ganho", "IC 95% do ganho"]]
    tempos = []
    for v, nome in [("P0", "Original"), ("PA", "Pré-cálculo"), ("PB", "Busca binária"),
                    ("PC", "Pré-alocação"), ("PD", "Escrita em blocos"), ("PALL", "Revisão completa")]:
        item = dados[v]
        tempos.append(item["tempo_mediano_s"])
        n = 2 if v == "PALL" else 3
        ganho = fmt(item["ganho_mediano"], n) + "×" if v != "P0" else "1,000×"
        ic = "–".join(fmt(x, n) for x in item["ic95"]) + "×" if v != "P0" else "—"
        linhas.append([v + "   " + nome, "", fmt(tempos[-1], 3), ganho, ic])
    d.tabela(linhas, [30, 19, 14, 14, 23], 6, 24, tempos)
    d.nota("Barras desde zero. Cada uma das 100 rodadas incluiu seis processos novos em série, uma thread, "
           "mesmos CSVs e ordem balanceada (semente 2026). Medimos da inicialização à saída, incluindo "
           "a gravação. Geração, pilotos, verificações e limpeza ficaram de fora. O cache não foi limpo.")
    d.h("O que significa o intervalo de 14,75× a 15,30×")
    d.p("Em cada rodada, dividimos o tempo de P0 pelo da variante. A mediana das 100 razões "
        "foi <b>15,09× para PALL</b>, mais rápida em todas as rodadas. A mediana da redução "
        "percentual pareada foi 93,37%. Não dividimos as medianas da tabela.")
    d.p("O bootstrap circular preservou os pares e a dependência local: sorteamos com reposição "
        "17 blocos de seis rodadas consecutivas e retivemos as primeiras 100 posições. Usamos os "
        "percentis 2,5 e 97,5 de 10.000 medianas (semente 42). O intervalo se refere à mediana "
        "nesta máquina, não à próxima execução ou ao treino.")
    d.p("<b>Custo de memória.</b> O tensor completo ocupa 12,8 MB em float32. Pré-alocar a saída "
        "isoladamente elevou a mediana do pico de memória residente de 163,7 para 174,7 MiB. "
        "O intervalo de PC inclui 1×, sem vantagem clara de tempo.")
    d.p("<b>Limite da atribuição.</b> PALL também troca cópias de tabelas por fatias NumPy. "
        "Um fatorial de 16 combinações, ainda não executado, permitiria "
        "testar se a pré-alocação ajuda mais quando a escrita em blocos está ativa.")
    d.fechar("Fontes: entrega/ablacao/{medicoes.csv, resumo.json}   ·   documentacao/PREPARO.md")


def treino(d, dados):
    d.abrir("Treino distribuído", "A leitura explica quase todo o ganho",
            "R4 terminou antes de R1 nas 100 sementes. O ganho mediano pareado foi <b>1,794× "
            "no laço</b> (50% centrais: 1,742× a 1,820×) e <b>1,517× no comando</b> "
            "(1,492× a 1,536×). Essas faixas são descritivas. Não houve bootstrap nos 400 treinos.")
    d.h("400 treinos   /   Mudanças cumulativas, uma por vez")
    d.p("Para cada semente de 1 a 100, iniciamos quatro treinos do zero, em série. A ordem balanceada "
        "(25 ciclos de Williams, semente 2026) colocou cada versão 25 vezes em cada posição. "
        "Mantivemos a GRU de 64 unidades, perda binária com logits, Adam a 0,01, 300 passos e "
        "dois processos DDP/Gloo, cada um com uma thread e lote nominal de 64.")
    linhas = [["Versão", "Laço (s)", "Comando (s)", "Ex./s", "CPU (%)", "RSS (MiB)", "AP média"]]
    for nome, r in zip(("R1   Controle", "R2   Partição", "R3   Blocos", "R4   Retomada"), dados.values(), strict=True):
        linhas.append([nome, fmt(r["treino_s"], 3), fmt(r["tempo_s"], 3), fmt(r["exemplos_s"], 0),
                       fmt(r["cpu_media_pct"], 0), fmt(r["rss_pico_mib"], 0), fmt(r["ap"], 5)])
    d.tabela(linhas, [20, 12, 16, 11, 13, 14, 14], 4)
    d.nota("Medianas, exceto AP. O laço inclui leitura e checkpoints; vale o tempo do processo mais lento. "
           "Vazão = 38.304 exemplos / tempo do laço. CPU média (100% por núcleo) e pico de memória "
           "residente (RSS) do comando: amostras a cada 100 ms, sujeitas à dupla contagem de memória compartilhada.")
    d.h("R1 para R2   /   Particionar os exemplos entre processos")
    d.p("O DDP sincroniza gradientes. Em R1, como no original, cada processo embaralhava todo o "
        "treino: 12.000 consumos para 6.000 pares na primeira época. Em R2, DistributedSampler "
        "divide uma permutação global, renovada por set_epoch. Cada processo recebeu 3.000 pares "
        "sem interseção. Com lotes parciais, ambas as versões consumiram 38.304 exemplos em 300 "
        "passos. A redução mediana de 0,19% no laço foi secundária à correção de cobertura.")
    d.h("R2 para R3   /   Selecionar o lote inteiro em memória")
    d.p("O leitor materializa os dados por processo e usa index_select, sem abrir 64 arquivos por "
        "lote cheio. A leitura acumulada mediana do processo 0 caiu de <b>4,725 s para 0,013 s</b>. "
        "Nas comparações pareadas, a redução mediana do laço foi 43,67% e o aumento mediano "
        "do pico de RSS foi 21,6 MiB. Em cada semente, R2, R3 e R4 tiveram índices, pesos e "
        "previsões idênticos.")
    d.h("R3 para R4   /   Retomar do próximo lote")
    d.p("A cada 50 passos, o processo 0 substitui atomicamente o arquivo com pesos, Adam, passo, "
        "configuração, assinatura dos dados, percurso e estados aleatórios por processo. Antes, "
        "salvava só os pesos. Na mediana pareada, as gravações do processo 0 custaram 17,1 ms "
        "a mais no total e o laço aumentou 0,016%.")
    d.p("<b>Teste único na V1, semente 11.</b> Parar no passo 150 e retomar até 300 reproduziu "
        "a ordem, os pesos, o Adam e as previsões do treino contínuo. A retomada exige a mesma "
        "topologia. A parada controlada não testa perda do disco.")
    d.fechar("Fontes: treino_400/{medicoes.csv, equivalencia.json}   ·   V1: entrega/metricas.json")


def validade(d, v1, tab):
    d.abrir("Validade temporal", "O que já se sabia no dia 150?",
            "No dia 150, a rede via a compra 6434 da entidade 52, feita em 149,73. A fraude, "
            "confirmada em 163,58, torna positivo o alvo de 120. Com 30 dias de observação e até "
            "21 para confirmação, o rótulo amadurece em <b>120 + 30 + 21 = 171</b>.")
    d.h("V1   /   O teste oficial e a decisão na data, semente 11")
    d.p("O histórico original já respeitava a data de confirmação. A restrição adicional é usar "
        "somente rótulos maduros no treino e na escolha de hiperparâmetros. Em T150 excluímos o "
        "corte 120 e reajustamos a normalização até 90. No dia 180 o modelo oficial já é elegível.")
    m = v1["execucoes"]
    a, b = (m["R4"]["cortes"][k] for k in ("150", "180"))
    d.tabela([["Previsão", "Cortes de treino", "Positivos / total", "Prevalência", "AP"],
              ["150   Retrospectiva", "60, 90, 120", "184 / 2.000", "9,20%", fmt(a["ap"], 4)],
              ["150   Operacional", "60, 90", "184 / 2.000", "9,20%", fmt(m["T150"]["ap"], 4)],
              ["180   Ambos os usos", "60, 90, 120", "201 / 2.000", "10,05%", fmt(b["ap"], 4)]],
             [28, 21, 20, 17, 14], 2, 21)
    d.nota("Os alvos de teste amadurecem em 201 e 231. A diferença em 150 não isola o atraso: também "
           "mudam a quantidade de dados e a normalização. T150 não integra a bateria de desempenho.")
    d.h("A partição melhorou o ranking de risco?")
    d.p("Average Precision (AP) pondera a precisão pelos incrementos de sensibilidade ao percorrer "
        "o ranking. Usamos average_precision_score, não a área trapezoidal. A AP conjunta reordena "
        "os 4.000 escores de cada treino, em vez de tirar a média das APs dos dois cortes.")
    d.p("<b>100 sementes.</b> A média passou de 0,25075 em R1 para 0,25187 em R4: +0,00112, com "
        "54 aumentos e 46 quedas. Em 150, passou de 0,26944 para 0,27150; em 180, de 0,24411 "
        "para 0,24467. As sementes não medem a incerteza sobre outros clientes.")
    d.p("<b>V1, semente 11.</b> AP de R4 menos R1: −0,00076 (IC 95%: −0,02186 a +0,01896; "
        "2.000 reamostragens pareadas por entidade). O intervalo não demonstra equivalência.")
    d.h("Referência tabular   /   " + ("Teste oficial retrospectivo" if tab else "Protocolo proposto, sem resultados"))
    d.p("Quantis, frequência, intervalos e estabelecimentos em 5, 10, 20, 30, 50 e 60 dias e histórico. "
        "Optuna: 40 tentativas por AP, treino em 60 e validação em 120. Ajuste final em 60/90/120. "
        "Boruta com floresta só no treino; mesmos hiperparâmetros nas duas versões enriquecidas.")
    if tab:
        linhas = [["Modelo", "AP conjunta", "AP em 150", "AP em 180"]]
        for modelo in tab["modelos"]:
            linhas.append([modelo["nome"], *[fmt(modelo[k], 5) for k in ("ap", "d150", "d180")]])
        d.tabela(linhas, [43, 19, 19, 19], altura=19)
        x, y = map(escape, tab["shap"])
        d.nota(f"GRU R4: semente 11. Boruta reteve {tab['k']} de {tab['n']} atributos. Líderes por média de "
               f"|SHAP|: {x} no completo e {y} após Boruta. {escape(tab['nota'])} "
               "Nessa simulação usamos parâmetros fixos, sem validação em 120. A liderança depende da data.")
    else:
        d.p("A comparação deve usar os mesmos pares e alvos da GRU R4 (semente 11), com e sem "
            "seleção de atributos no LightGBM. Quantis, frequência e diversidade de estabelecimentos "
            "resumem um histórico diferente das últimas 64 compras. Não se isola apenas a arquitetura.")
        d.nota("Para os dois modelos tabulares, calcular SHAP no teste em log-odds. As atribuições descrevem "
               "o modelo, não causas de fraude. Validar em 120 também impede uso operacional no dia 150.")
    d.fechar("Fontes: entrega/metricas.json   ·   treino_400/medicoes.csv" + ("   ·   entrega/sintese.json" if tab else ""))


def escala(d, dados):
    d.abrir("Escala e operação", "Quantos processos valem a pena?",
            ("<b>Quatro processos e uma thread por processo.</b> O menor tempo de laço em 100/100 "
             "rodadas e de comando em 97/100. Contra P2T1, o pico mediano de RSS sobe de 1.120 para "
             "1.580 MiB. Abaixo, a V1 dá contexto: uma medição por configuração, não o fatorial."
             if dados else "<b>V1:</b> uma medição por configuração, sem evidência de escala superlinear."))
    d.tabela([["V1   /   R4 em CPU", "Lote local", "Laço (s)", "Ex./s", "Comando (s)", "RSS (MiB)"],
              ["1 processo, 2 threads", "128", "13,12", "2.920", "21,54", "532"],
              ["2 processos, 1 thread cada", "64", "6,42", "5.963", "11,95", "1.039"]],
             [26, 14, 13, 11, 19, 17], altura=22)
    d.nota("DDP/Gloo em ambos os casos, semente 11. No processo 0 de R4 com dois processos, backward "
           "levou 4,95 s, incluindo comunicação sobreposta. A barreira final de 0,13 ms não mede o all-reduce.")
    d.h("Fatorial de CPU   /   " + ("Medianas do laço em segundos" if dados else "Protocolo em andamento"))
    d.p("O protocolo cruza 1, 2 e 4 processos (P) com 1, 2 e 4 threads por processo (T): 100 rodadas "
        "de nove configurações R4, 900 execuções em série. Sementes 0 para dados, 11 para treino e "
        "2026 para ordem balanceada. São 300 passos, lote global nominal 128 e 38.304 exemplos. "
        "O protocolo verifica os índices por processo contra os lotes globais reconstruídos.")
    if dados:
        linhas = [["Processos", "T = 1", "T = 2", "T = 4"]]
        for p, linha in zip((1, 2, 4), dados["treino"], strict=True):
            linhas.append([f"P = {p}", *[fmt(x, 3) for x in linha]])
        d.tabela(linhas, [31, 23, 23, 23], altura=19)
        d.nota(f"{escape(dados['nota'])} Passar de uma para quatro threads reduz o tempo com "
               "um processo, mas aumenta com quatro: interação mediana de +4,70 s entre os extremos.")
    else:
        d.p("Comparar os tempos do laço e do comando dentro de cada rodada, além de vazão, CPU e "
            "RSS. Contrastar P1T4, P2T2 e P4T1 mantém quatro threads de cálculo no total. Em P4T4 "
            "há 16 threads para dez núcleos; a disputa por recursos pode anular o ganho.")
        d.nota("Critério de decisão: para reduzir o tempo até a entrega das previsões, priorizar o comando completo. "
               "O menor tempo de laço pode não compensar o custo de iniciar processos. A análise aguarda as "
               "100 rodadas, sem classificar configurações por resultados parciais.")
    d.h("Próximos passos, em ordem de prioridade")
    d.p("<b>1. Localizar o limite em CPU.</b> Separar a avaliação serial e medir cálculo, coletivas e "
        "sobreposição em janela dedicada do PyTorch Profiler. Para bases maiores, limitar o cache "
        "de blocos por processo e monitorar a espera por dados e a memória.")
    d.p("<b>2. Testar 1, 2 e 4 GPUs NVIDIA, sem extrapolar a CPU.</b> Um processo por GPU, "
        "torchrun, LOCAL_RANK e NCCL. Modelo e lotes na GPU; comprimentos na CPU. Lote global 128, "
        "lotes locais 128, 64 e 32, com os mesmos índices do R4. Sincronizar CUDA nas fronteiras e "
        "medir o processo mais lento, vazão, utilização, VRAM, cópia e all-reduce. "
        "S(p) = T(1)/T(p) e E(p) = S(p)/p. Adotar mais GPUs só se a eficiência compensar; "
        "uma GRU pequena pode perder o ganho na comunicação.")
    d.p("<b>3. Vários nós, se uma máquina não bastar.</b> Rank global, rendezvous compartilhado, "
        "blocos em cache local e checkpoint visível a todos. A retomada exige a mesma topologia. "
        "Medir rede e o nó mais lento. Não há medições em GPU nem em vários nós; o desenho está em "
        "documentacao/GPU.md.")
    d.p("<b>4. Validar o risco em novas datas.</b> O simulador muda o risco de um perfil no dia 120. "
        "Dois cortes com os mesmos clientes não demonstram estabilidade, calibração ou retorno financeiro.")
    d.nota("<b>Autoria e IA.</b> A Dock forneceu gerador e código original. O assistente de IA no Grok Build "
           "apoiou o planejamento, a revisão do código, testes, execução, análise e redação dos materiais. "
           "ReportLab gera o PDF. Os números vêm das execuções locais.")
    d.fechar("Fontes: entrega/metricas.json   ·   escala/executar.py" + ("   ·   entrega/sintese.json" if dados else ""))


def montar(sintese):
    v1, ab = ler("metricas.json"), ler("ablacao/resumo.json")
    saida = BytesIO()
    d = Relatorio(saida)
    decisao(d, v1, ab)
    preparo(d, ab)
    treino(d, treinos())
    validade(d, v1, sintese.get("challenger"))
    escala(d, sintese.get("escala"))
    d.c.save()
    return saida.getvalue()


def gerar():
    destino = ENTREGA / "relatorio.pdf"
    v1 = RAIZ / "estudo/01_revisao/resultados/v1/relatorio.pdf"
    sintese = ler("sintese.json") if RESULTADOS["sintese.json"].is_file() else {}
    pdf = montar(sintese)
    if destino.is_file() and not v1.exists():
        v1.parent.mkdir(exist_ok=True)
        with v1.open("xb") as copia:
            copia.write(destino.read_bytes())
    QA.mkdir(exist_ok=True, parents=True)
    temporario = QA / "relatorio.tmp.pdf"
    temporario.write_bytes(pdf)
    temporario.replace(destino)
    print(f"{destino} | 5 páginas | síntese: {', '.join(sintese) or 'ausente'}")


if __name__ == "__main__":
    gerar()
