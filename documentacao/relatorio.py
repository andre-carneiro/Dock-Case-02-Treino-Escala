"""Gera o relatório técnico de quatro páginas a partir do pacote publicado."""
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

PASTA = Path(__file__).resolve().parents[1] / "entrega"
LARGURA, ALTURA = A4
MARGEM = 44
UTIL = LARGURA - 2 * MARGEM
TINTA, VERDE, CINZA, FUNDO = "#102D30", "#006F62", "#475E60", "#EAF5F1"


def fmt(n, casas=2):
    return f"{n:,.{casas}f}".translate(str.maketrans(",.", ".,"))


class Relatorio:
    """Fluxo vertical com limite de página explícito para não cortar texto."""
    def __init__(self):
        self.pdf = Canvas(str(PASTA / "relatorio.pdf"), pagesize=A4)
        self.pdf.setTitle("Treino em escala e dados | Diagnóstico da GRU")
        self.pdf.setAuthor("Case técnico 02")
        self.y = ALTURA

    def texto(self, x, y, valor, tamanho, cor=TINTA, negrito=False, direita=False):
        self.pdf.setFont("Helvetica-Bold" if negrito else "Helvetica", tamanho)
        self.pdf.setFillColor(HexColor(cor))
        desenhar = self.pdf.drawRightString if direita else self.pdf.drawString
        desenhar(x, y, valor)

    def pagina(self, numero, tema, titulo):
        if numero > 1:
            self.fechar()
        self.texto(MARGEM, ALTURA - 48, f"CASE 02    /    {tema.upper()}", 10, VERDE, True)
        self.texto(LARGURA - MARGEM, ALTURA - 48, f"0{numero}  /  04", 10, CINZA, direita=True)
        self.texto(MARGEM, ALTURA - 92, titulo, 24, TINTA, True)
        self.y = ALTURA - 112

    def fechar(self):
        if self.y < 48:
            raise ValueError(f"Conteúdo excede a página {self.pdf.getPageNumber()}: {self.y}")
        self.texto(MARGEM, 30, "DOCK    /    RESEARCH SCIENTIST                                    "
                   "Fonte: entrega/metricas.json    |    Dados sintéticos", 8.5, CINZA)
        self.pdf.showPage()

    def p(self, mensagem, destaque=False):
        estilo = ParagraphStyle("texto", fontName="Helvetica", fontSize=11.5 if destaque else 10.6,
                                leading=16 if destaque else 15, textColor=HexColor(VERDE if destaque else TINTA))
        paragrafo = Paragraph(mensagem, estilo)
        _, h = paragrafo.wrap(UTIL, ALTURA)
        paragrafo.drawOn(self.pdf, MARGEM, self.y - h)
        self.y -= h + 10

    def h(self, titulo):
        self.y -= 17
        self.texto(MARGEM, self.y, titulo, 13, VERDE, True)
        self.y -= 9

    def tabela(self, linhas, larguras):
        for i, linha in enumerate(linhas):
            self.y -= 25
            if i % 2 == 0:
                self.pdf.setFillColor(HexColor(FUNDO))
                self.pdf.rect(MARGEM, self.y, UTIL, 25, fill=1, stroke=0)
            x = MARGEM
            for j, (valor, largura) in enumerate(zip(linha, larguras, strict=True)):
                coluna = UTIL * largura
                self.texto(x + (coluna - 7 if j else 7), self.y + 8, str(valor),
                           9.4, VERDE if not i else TINTA, not i, bool(j))
                x += coluna
        self.y -= 12


def gerar():
    pacote = json.loads((PASTA / "metricas.json").read_text())
    m, r, b = pacote["execucoes"], pacote["resumo"], pacote["bootstrap"]
    original, final = m["R0"], m["R4"]
    doc = Relatorio()
    doc.pagina(1, "Decisão", "Detecção de fraude: treino em CPU")
    doc.p(f"<b>Recomendação: adotar a leitura em blocos e a partição por processo.</b> "
          f"Na rodada de referência, o pipeline passou de {fmt(r['original_s'])} s para "
          f"{fmt(r['revisado_s'])} s ({fmt(r['aceleracao_total'])}×). A evidência é de ganho "
          "de sistema. Não há base para afirmar melhora preditiva.", True)
    doc.h("O que o experimento mede")
    doc.p("Cada amostra reúne até 64 eventos de uma entidade até o corte c. A GRU prevê ao menos "
          "uma fraude em (c, c + 30]. O gerador com semente 0 produziu 252.831 eventos de 2.000 "
          "entidades. Os cinco cortes geraram 6.000 pares de treino e 4.000 de teste. A métrica "
          "é Average Precision (AP) calculada sobre os logits, não área trapezoidal.")
    doc.tabela([
        ["Tempo de parede", "Original", "Revisado", "Razão"],
        ["Geração compartilhada (s)", fmt(m["geracao"]["tempo_s"]), fmt(m["geracao"]["tempo_s"]), "1,00×"],
        ["Preparo (s)", fmt(m["preparo_original"]["tempo_s"]), fmt(m["preparo"]["tempo_s"]),
         fmt(m["preparo_original"]["tempo_s"] / m["preparo"]["tempo_s"]) + "×"],
        ["Comando de treino (s)", fmt(original["tempo_s"]), fmt(final["tempo_s"]),
         fmt(original["tempo_s"] / final["tempo_s"]) + "×"],
        ["Total (s)", fmt(r["original_s"]), fmt(r["revisado_s"]), fmt(r["aceleracao_total"]) + "×"],
        ["AP oficial conjunta", fmt(original["ap"], 4), fmt(final["ap"], 4), "—"],
    ], [.43, .19, .21, .17])
    doc.p("R0 é o programa recebido, sem controle da semente do treino. R4 usa a semente 11. "
          "O comando inclui inicialização, treino, avaliação e encerramento. A razão de ponta a ponta "
          "descreve duas execuções, não isola uma causa. Cache e aquecimento não foram controlados.")
    doc.h("O que foi priorizado")
    doc.p("<b>1. Validade.</b> DDP sincroniza gradientes, mas cada processo original percorre o treino "
          "inteiro. Além disso, o primeiro teste retrospectivo usa rótulos ainda indisponíveis naquela data.")
    doc.p("<b>2. Leitura.</b> Abrir um arquivo por exemplo repete trabalho milhares de vezes. "
          "A revisão preserva as sequências e lê um lote de cada vez em memória.")
    doc.p("<b>3. Recuperação.</b> Pesos não recuperam os momentos do Adam nem a posição na época. "
          "A V1 verifica uma interrupção e uma retomada completas.")
    doc.p("Ambiente: Apple M2 Pro, 10 núcleos, 16 GiB, macOS ARM64, Python 3.12, PyTorch/Gloo. "
          "Sem GPU e sem dados externos. Os comandos e as versões acompanham o código.")

    doc.pagina(2, "Desempenho", "O custo de abrir um arquivo por amostra")
    doc.p("A comparação que isola o armazenamento é <b>R2 contra R3</b>: mesma ordem de exemplos, "
          "mesma inicialização, mesmo modelo e mesmo orçamento de atualizações. Apenas a leitura muda.", True)
    doc.h("Controles pareados por semente")
    doc.p("R1 reproduz o embaralhamento independente por processo, com medição interna. R2 corrige "
          "a partição. R3 troca arquivos individuais por blocos. R4 adiciona checkpoint completo. "
          "Todos usam Adam a 0,01, perda binária com logits, lote 64 por processo e 300 passos.")
    linhas = [["Controle", "Treino (s)", "Mín.–máx. (s)", "Ex./s", "CPU (%)", "RSS (MiB)", "AP"]]
    for nome in ("R1", "R2", "R3", "R4"):
        v = r[nome]
        tempo = v["treino_s"]
        linhas.append([nome, fmt(tempo["mediana"]), f"{fmt(tempo['min'])}–{fmt(tempo['max'])}",
                       fmt(v["exemplos_s"]["mediana"], 0), fmt(v["cpu_media_pct"]["mediana"], 0),
                       fmt(v["rss_pico_mib"]["mediana"], 0), fmt(v["ap"]["mediana"], 4)])
    doc.tabela(linhas, [.13, .14, .195, .12, .13, .155, .13])
    doc.p("Medianas das sementes 11, 22 e 33, com ordem variada. Treino = laço do processo mais lento, "
          "incluindo leitura e checkpoints. Vazão = exemplos reais de todos os processos / tempo do laço. "
          "CPU e pico de RSS cobrem o comando inteiro; 100% equivale a um núcleo. Amostragem a cada "
          "~100 ms: picos curtos podem escapar e a soma do RSS pode repetir memória compartilhada.")
    doc.h("A hipótese de I/O foi testada diretamente")
    antes, depois = [m[k]["ranks"][0] for k in ("R2", "R3")]
    doc.p(f"No processo 0, semente 11, o tempo acumulado de leitura caiu de {fmt(antes['leitura_s'], 3)} "
          f"para {fmt(depois['leitura_s'], 3)} s. O percentil 95 por lote passou de "
          f"{fmt(antes['leitura_p95_ms'], 3)} para {fmt(depois['leitura_p95_ms'], 3)} ms. "
          f"A carga inicial mudou de {fmt(antes['carga_inicial_s'], 3)} para "
          f"{fmt(depois['carga_inicial_s'], 3)} s. O tempo mediano de treino de R2 foi "
          f"{fmt(r['R2']['treino_s']['mediana'] / r['R3']['treino_s']['mediana'])}× o de R3.")
    doc.p("Uma única ordenação e buscas binárias delimitam o histórico. O índice contém os alvos; "
          "os arquivos contíguos guardam atributos e comprimentos. A máscara é reconstruída. Cada processo "
          "materializa seu split, o que custa RAM. Para volumes maiores, usar blocos menores e cache limitado.")
    doc.h("O que permanece igual")
    doc.p("Os 10.000 índices, tensores, comprimentos, rótulos e máscaras foram verificados contra o "
          "original. Em cada semente, R2, R3 e R4 terminaram com a mesma sequência de lotes, pesos e "
          "previsões. A mudança R1 para R2 altera deliberadamente a composição dos lotes.")

    doc.pagina(3, "Validade", "O que era possível saber no dia 150?")
    doc.p("Os atributos usam eventos e confirmações até o corte. Já o rótulo precisa de 30 dias de "
          "observação e até 21 dias para confirmação. <b>O alvo do corte 120 só amadurece no dia 171.</b>", True)
    doc.h("Avaliação oficial e simulação operacional")
    doc.p("O protocolo oficial mantém treino em 60/90/120 para comparar sistemas. Para simular uma "
          "decisão em t, exigimos que c + 51 não ultrapasse t. No dia 150, treinamos com 60/90, reajustando "
          "a normalização com eventos até 90. No dia 180, R4 já é elegível. Nenhuma configuração foi "
          "selecionada pela AP de teste.")
    a, c = final["cortes"]["150"], final["cortes"]["180"]
    doc.tabela([
        ["Previsão", "Último treino", "Positivos / n", "Prevalência", "AP"],
        ["150 retrospectiva", "120", f"{a['positivos']} / 2.000", fmt(a["prevalencia"] * 100) + "%", fmt(a["ap"], 4)],
        ["150 operacional", "90", f"{a['positivos']} / 2.000", fmt(a["prevalencia"] * 100) + "%", fmt(m["T150"]["ap"], 4)],
        ["180 operacional", "120", f"{c['positivos']} / 2.000", fmt(c["prevalencia"] * 100) + "%", fmt(c["ap"], 4)],
    ], [.265, .19, .19, .195, .16])
    doc.p("Semente 11. Os alvos de teste amadurecem nos dias 201 e 231, ambos observáveis até 240. "
          "A diferença entre os dois treinos de 150 também reflete tamanho da base e normalização. "
          "Não é uma estimativa isolada do efeito do atraso. A AP conjunta oficial não é média das APs.")
    doc.h("Qual é a incerteza da mudança de amostragem?")
    doc.p(f"Na avaliação oficial, a diferença de AP entre R4 e R1 foi {fmt(b['delta_ap'], 5)} "
          f"(IC percentil de 95%: {fmt(b['ic95'][0], 5)} a {fmt(b['ic95'][1], 5)}). "
          f"Bootstrap pareado com {fmt(b['validas'], 0)} sorteios válidos, semente 2026. "
          "Reamostramos entidades inteiras, com os mesmos pesos nos dois modelos e nos dois cortes.")
    doc.p("O intervalo condiciona a análise aos modelos da semente 11 e aos períodos observados. "
          "Não mede a variação de treinar novamente, nem garante equivalência preditiva. A equivalência "
          "da troca de armazenamento foi testada diretamente, sem depender de significância estatística.")
    doc.h("Limites para extrapolar")
    doc.p("Há dois cortes de teste e um perfil muda de risco a partir do dia 120 no gerador. "
          "As 2.000 entidades aparecem em todos os cortes. Não há evidência sobre novos clientes, "
          "estabilidade de longo prazo, calibração ou retorno financeiro em dados reais.")

    doc.pagina(4, "Operação", "Distribuição, recuperação e escala")
    doc.h("Partição correta antes de buscar velocidade")
    doc.p("Na primeira época, R1 consumiu 12.000 registros para cobrir 6.000 pares únicos. "
          "R2 consumiu 6.000 sem repetição. DistributedSampler divide a mesma permutação entre os "
          "processos e set_epoch a renova. Mantemos o último lote parcial e registramos repetições "
          "de preenchimento se o tamanho não for divisível pelo número de processos.")
    doc.h("Retomar exige mais do que os pesos")
    rank = final["ranks"][0]
    doc.p(f"A cada 50 passos, o processo 0 substitui atomicamente o checkpoint com modelo, Adam, passo, "
          f"configuração, hash dos dados, geradores aleatórios e histórico resumido de cada processo. "
          f"Custo acumulado no processo 0: {fmt(rank['checkpoint_s'], 3)} s na semente 11. "
          "O passo identifica a próxima posição na permutação. Treinar 150 passos e reiniciar até "
          "300 reproduziu pesos, Adam, ordem e previsões do treino contínuo. Exige a mesma topologia; "
          "a parada controlada não simula perda do disco ou falha na gravação.")
    doc.h("Um ou dois processos em CPU?")
    doc.p(f"Com DDP nos dois cenários, lote global 128 e duas threads de cálculo no total, "
          f"o laço levou {fmt(m['um_processo']['treino_s'])} s em um processo e "
          f"{fmt(final['treino_s'])} s em dois. Aceleração {fmt(r['aceleracao_2_processos'])}×; "
          f"eficiência nominal {fmt(100*r['eficiencia_2_processos'], 1)}%. Uma única medição, "
          "com diferentes lotes locais e uso efetivo de CPU, não demonstra escala superlinear.")
    doc.p(f"No processo 0, o backward com DDP consumiu {fmt(rank['backward_ddp_s'])} s e a barreira "
          f"final anterior à avaliação, {fmt(1000*rank['barreira_final_s'], 2)} ms. A primeira duração "
          "mistura cálculo e comunicação sobreposta. A segunda não mede o custo do all-reduce.")
    doc.h("Próximos testes, em ordem")
    doc.p("<b>1.</b> Repetir escala sob carga controlada. Inspecionar coletivas e sobreposição com "
          "PyTorch Profiler em uma janela separada. A avaliação serial pode se tornar um gargalo.")
    doc.p("<b>2.</b> Em NVIDIA, usar torchrun, um processo por GPU, LOCAL_RANK e NCCL. Manter "
          "comprimentos na CPU, testar memória fixada e cópias assíncronas. Em 1/2/4 GPUs medir "
          "tempo sincronizado, vazão, uso de GPU, VRAM, transferência e rede com lote global fixo. "
          "Em vários nós, particionar pelo rank global e usar armazenamento acessível e cache local.")
    doc.p("<b>3.</b> Validar em mais datas e comparar com um modelo tabular. Sem medições de GPU. "
          "Ferramentas e participação de IA na implementação e redação estão descritas no README.")
    doc.fechar()
    doc.pdf.save()


if __name__ == "__main__":
    gerar()
