// Na raiz: node documentacao/defesa.cjs. Não executa os experimentos.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const PptxGenJS = require("pptxgenjs");
const JSZip = require("jszip");
const raiz = path.resolve(__dirname, "..");
const entrega = path.join(raiz, "entrega");
const arquivo = path.join(entrega, "apresentacao.pptx");
const anterior = path.join(raiz, "estudo/01_revisao/resultados/v1/apresentacao.pptx");
const fonte = path.join(entrega, "sintese.json");
const { resumo, execucoes: v1 } = require(path.join(raiz, "estudo/01_revisao/resultados/metricas.json"));
const prep = require(path.join(raiz, "estudo/02_preparo/resultados/resumo.json"));
const { escala, challenger } = fs.existsSync(fonte) ? JSON.parse(fs.readFileSync(fonte, "utf8")) : {};
const fmt = (n, d = 2) => n.toLocaleString("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d });
const ganho = `${fmt(prep.PALL.ganho_mediano)}×`;
const intervalo = prep.PALL.ic95.map(x => fmt(x)).join("–") + "×";
// Medianas em segundos, nas sementes 1–100. Fonte: treino_400/medicoes.csv,
// PLANO_EXECUCAO.md, etapa 7. Não usar resumo.R1–R4 (três sementes da V1).
const laco = [11.118, 11.088, 6.181, 6.194];

// Aceita as duas campanhas separadamente; nunca preenche lacunas com zeros.
const textoCurto = s => typeof s === "string" && s.trim() && !/[\r\n]/.test(s);
if (escala !== undefined) {
  assert(escala?.treino?.length === 3 && escala.treino.every(linha =>
    linha.length === 3 && linha.every(t => Number.isFinite(t) && t > 0)),
  "escala.treino: esperada matriz 3 × 3 de segundos positivos");
  assert([escala.melhor, escala.comando, escala.nota].every(textoCurto), "Síntese da escala incompleta");
}
if (challenger !== undefined) {
  const c = challenger;
  assert(Number.isInteger(c?.n) && Number.isInteger(c.k) && c.n >= c.k && c.k >= 0,
    "Contagens de atributos inválidas");
  assert(c.modelos?.length === 3 && c.modelos.every(m => textoCurto(m.nome) &&
    [m.ap, m.d150, m.d180].every(v => Number.isFinite(v) && v >= 0 && v <= 1)),
  "Esperados três modelos com AP conjunta, do dia 150 e do dia 180");
  assert(c.shap?.length === 2 && c.shap.every(textoCurto) && textoCurto(c.nota),
    "Faltam líderes SHAP ou nota da comparação");
}

const tema = {
  name: "Dock · Eventos e sequências", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: {
    dk1: "103335", lt1: "FFFFFF", dk2: "425D61", lt2: "E7F4F0",
    accent1: "007460", accent2: "83E9BD", accent3: "AD402A", accent4: "FFC49B",
    accent5: "4F7483", accent6: "C9DDDB", hlink: "006A59", folHlink: "713F70",
  },
};
const deck = new PptxGenJS();
deck.layout = "LAYOUT_WIDE";
deck.title = "Treino em escala para previsão de fraude";
deck.author = "Case técnico 02";
deck.subject = "GRU em CPU, avaliação temporal e recuperação";
deck.theme = { headFontFace: tema.headFontFace, bodyFontFace: tema.bodyFontFace };
const C = deck.SchemeColor;
const escuro = nome => ["ABERTURA", "DECISAO"].includes(nome);
const padrao = { margin: 0, paraSpaceAfter: 0, paraSpaceBefore: 0, lang: "pt-BR" };
const campo = (name, type, x, y, w, h, fontSize, color, bold = true) =>
  ({ placeholder: { options: { ...padrao, name, type, x, y, w, h, fontSize, color, bold } } });
for (const nome of ["ABERTURA", "ANALISE", "GRAFICO", "TABELA", "DECISAO"]) {
  const fundo = escuro(nome);
  const cor = fundo ? C.accent2 : C.accent1;
  const leve = fundo ? C.accent6 : C.text2;
  const objetos = [
    campo("rotulo", "body", .73, .48, 11.95, .31, 13, cor),
    campo("titulo", "title", .70, .91, 12, .80, nome === "ABERTURA" ? 42 : 36,
      fundo ? C.background1 : C.text1),
    { text: { text: "DOCK    /    CASE 02     ·     TREINO EM ESCALA E DADOS", options: {
      ...padrao, isTextBox: true, objectName: "Rodapé", x: .74, y: 6.74, w: 5.6, h: .24,
      fontSize: 10, bold: true, color: leve } } },
    campo("fonte", "body", 6.1, 6.74, 5.8, .24, 10, leve, false),
  ];
  if (nome === "GRAFICO") objetos.push(campo("grafico", "chart", .66, 2.09, 7.15, 3.86, 15, C.text1));
  if (nome === "TABELA") objetos.push(campo("tabela", "table", .73, 2.28, 7.18, 2.62, 16, C.text1));
  deck.defineSlideMaster({
    title: nome, background: { color: fundo ? C.text1 : C.background1 }, objects: objetos,
    slideNumber: { x: 12.12, y: 6.74, w: .48, h: .24, fontSize: 11, color: cor, margin: 0, align: "right" },
  });
}

let secao, duracao = 0;
function tela(layout, grupo, rotulo, titulo, origem, segundos, fala) {
  if (grupo !== secao) {
    secao = grupo;
    deck.addSection({ title: grupo });
  }
  const slide = deck.addSlide({ masterName: layout, sectionTitle: grupo });
  slide.addText(rotulo.toUpperCase(), { placeholder: "rotulo", charSpacing: 1.25 });
  slide.addText(titulo, { placeholder: "titulo" });
  slide.addText(origem, { placeholder: "fonte", align: "right" });
  duracao += segundos;
  slide.addNotes(`${Math.floor(segundos / 60)}:${String(segundos % 60).padStart(2, "0")} de fala. ${fala}`);
  return slide;
}
function txt(s, nome, texto, x, y, w, h, tamanho = 18, color = C.text1, bold = false) {
  s.addText(texto, { ...padrao, objectName: nome, isTextBox: true, x, y, w, h,
    fontSize: tamanho, color, bold, valign: "middle" });
}
function ponto(s, x, y, cor, d = .19) {
  s.addShape(deck.ShapeType.ellipse, { x, y, w: d, h: d, objectName: "Evento",
    fill: { color: cor }, line: { transparency: 100 } });
}
function destaque(s, nome, texto, y = 5.76, tamanho = 17) {
  ponto(s, .75, y + .24, C.accent1, .17);
  txt(s, nome, texto, 1.1, y, 11.52, .66, tamanho, C.text1, true);
}
function barras(s, titulo, categorias, valores, cores) {
  s.addChart(deck.ChartType.bar, [{ name: "Segundos", labels: categorias,
    values: valores.map(v => +v.toFixed(3)) }], {
    placeholder: "grafico", objectName: titulo, barDir: "col", barGrouping: "clustered",
    chartColors: cores.map(k => tema.colors[k]), showTitle: true, title: titulo,
    titleFontFace: "+mn-lt", titleFontSize: 16, titleColor: C.text1,
    showLegend: false, showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.000", dataLabelColor: C.text1, dataLabelFormatFontSize: 14,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelRotate: 0,
    catAxisLabelFontSize: 14, valAxisLabelFontSize: 11, valAxisMinVal: 0, valAxisMaxVal: 15,
    valAxisMajorUnit: 3, catAxisLabelColor: C.text2, valAxisLabelColor: C.text2,
    catAxisLineShow: false, valAxisLineShow: false, catGridLine: { style: "none" },
    valGridLine: { color: tema.colors.accent6, size: .55 },
  });
}
function tabela(s, nome, linhas, larguras) {
  const celulas = linhas.map((linha, i) => linha.map((text, j) => ({
    text, options: {
      align: j ? "right" : "left", bold: !i || !j,
      color: !i ? C.background1 : C.text1,
      fill: { color: !i ? C.text1 : i % 2 ? C.background2 : C.background1 },
    },
  })));
  s.addTable(celulas, {
    objectName: nome, placeholder: "tabela", w: 7.18, colW: larguras, rowH: .65,
    fontSize: 16, valign: "middle", margin: [.06, .13, .06, .13], autoPage: false,
    border: { type: "none" }, paraSpaceAfter: 0, paraSpaceBefore: 0,
  });
}

// 1. Os denominadores são distintos: não multiplicar ganhos nem somar percentuais.
let s = tela("ABERTURA", "Problema e referência", "Dock   /   Case 02     ·     GRU em CPU",
  deck.title, "Preparo: 100 rodadas    /    Treino: 100 sementes", 55,
  "A pergunta é se podemos treinar a mesma rede para ordenar entidades por risco de fraude em menos tempo. Recomendo gravar e ler as sequências em blocos, particionar os exemplos e salvar o estado completo do treino. Comparamos o preparo em 100 rodadas. Em outra bateria, comparamos o controle instrumentado R1 e a revisão R4 em 100 sementes. O comando inclui inicialização e avaliação, mas não o preparo. Os ganhos não se multiplicam. O que mudou de forma consistente foi o tempo, não a qualidade da ordenação.");
txt(s, "Tese", "A leitura em blocos reduziu o tempo de treino sem alterar as previsões da GRU com os mesmos lotes.",
  .74, 1.99, 11.7, .95, 25, C.background2);
for (const [i, valor, nome, origem] of [
  [0, ganho, "mais rápido no preparo", "Original → revisão completa"],
  [1, "−44,27%", "no tempo do laço", "R1 → R4, 300 atualizações"],
  [2, "−34,09%", "no comando de treino", "R1 → R4, incluindo avaliação"],
]) {
  const x = .75 + 4.04 * i;
  ponto(s, x, 3.48, i ? C.accent2 : C.accent4);
  txt(s, "Ganho", valor, x, 3.85, 3.9, 1.04, 47, i ? C.accent2 : C.accent4, true);
  txt(s, "Relógio", nome, x, 5, 3.97, .49, 20, C.background1, true);
  txt(s, "Comparação", origem, x, 5.61, 3.94, .49, 15, C.accent6);
}

// 2. Exemplo temporal observado, não uma ilustração hipotética.
s = tela("ANALISE", secao, "Validade temporal   /   Entidade 52, compra 6434",
  "No dia 150, a fraude ainda não era conhecida", "Gerador do case, semente 0    /    V1 · T150 e R4", 95,
  "Os 252.831 eventos sintéticos cobrem 2.000 entidades em 240 dias. Para cada par entidade e corte, queremos ao menos uma fraude nos 30 dias seguintes. O dia do corte não entra no alvo. A compra 6434 torna positivo o corte 120, mas em 150 seu valor já era visível e a confirmação ainda não. O código original respeitava a data das variáveis. O risco está nos rótulos de treino: esperamos mais 21 dias para completar inclusive os negativos. No teste oficial, treinamos em 60, 90 e 120 para avaliar 150 e 180. Para decidir em 150, retiramos o corte 120 e reajustamos a normalização até 90. Na V1, semente 11, a AP retrospectiva foi 0,2765 e a operacional, 0,2750 para os mesmos 184 positivos de 2.000. Mudaram o treino e a normalização: não é um efeito isolado do atraso.");
txt(s, "Alvo", "Previsão por entidade: alguma fraude nos próximos 30 dias? A confirmação pode levar mais 21 dias.",
  .74, 1.93, 11.9, .66, 19);
for (const [i, dia, evento] of [[0, "120", "Corte de treino"], [1, "149,73", "Compra"],
  [2, "150", "Primeiro teste"], [3, "163,58", "Confirmação"], [4, "171", "Rótulo maduro"]]) {
  const x = .76 + i * 2.44;
  const cor = i === 2 ? C.accent3 : C.accent1;
  ponto(s, x, 2.98, cor);
  txt(s, "Dia", dia, x, 3.28, 2.31, .77, 36, cor, true);
  txt(s, "Evento", evento, x, 4.07, 2.35, .45, 17, C.text2);
}
txt(s, "Elegibilidade", "Dia 150: treinar em 60 e 90.   Dia 180: incluir também 120, já maduro.",
  .74, 4.96, 11.85, .56, 21, C.text1, true);
txt(s, "Simulação", `V1, semente 11   /   Average Precision (AP) em 150: ${fmt(v1.R4.cortes[150].ap, 4)} no teste retrospectivo e ${fmt(v1.T150.ap, 4)} no operacional.`,
  .75, 5.76, 11.86, .56, 17, C.text2);

// 3. R0 não fornece um tempo de laço instrumentado.
s = tela("TABELA", secao, "Referência V1   /   Uma execução por versão",
  "Do original intacto à revisão completa", "V1 · metricas.json    /    Apple M2 Pro, 16 GiB", 70,
  "Primeiro executamos o código recebido sem alterar os scripts. A referência R0 não controla a semente do treino nem mede separadamente o laço. Comparamos o comando inteiro, com inicialização, avaliação e encerramento. Para o total, incluímos também a geração compartilhada e o preparo de cada versão. A AP é Average Precision, uma medida de ordenação dos 4.000 pares de teste juntos, não a fração de fraudes detectadas. Uma execução com sementes não comparáveis não separa o efeito de cada mudança. Para isso passamos aos controles pareados.");
tabela(s, "Referência original e revisada", [
  ["Métrica", "R0 original", "R4 revisado"],
  ["Comando de treino", `${fmt(v1.R0.tempo_s)} s`, `${fmt(v1.R4.tempo_s)} s`],
  ["Ponta a ponta", `${fmt(resumo.original_s)} s`, `${fmt(resumo.revisado_s)} s`],
  ["AP oficial conjunta", fmt(v1.R0.ap, 4), fmt(v1.R4.ap, 4)],
], [3.26, 1.92, 2]);
txt(s, "Razão", `${fmt(resumo.aceleracao_total)}×`, 8.46, 2.1, 4, 1.02, 53, C.accent1, true);
txt(s, "Escopo", "de ponta a ponta", 8.5, 3.26, 4, .52, 22, C.text1, true);
txt(s, "Etapas", "Geração, preparo e comando de treino com avaliação.", 8.5, 3.99, 4, .97, 18, C.text2);
destaque(s, "Ressalva", "R0 não registrou a semente de treino. R4 usou a semente 11. A comparação é descritiva.", 5.52);

// 4. A ablação não é o fatorial 2⁴ proposto.
s = tela("GRAFICO", "Evidências experimentais", "Preparo   /   600 execuções em 100 rodadas",
  "Gravar em blocos trouxe o maior ganho isolado", "Preparo · ablacao/resumo.json    /    100 pares por contraste", 100,
  "Cada rodada executou seis versões em série e em ordem balanceada, com os mesmos CSVs. P0 é o original. A antecipa atributos reutilizáveis; B localiza o corte por busca binária em tempos ordenados; C pré-aloca a matriz; D troca dez mil arquivos individuais por blocos. D isolado acelerou 1,489 vez. C sozinho não mostrou ganho claro: seu intervalo inclui 1. PALL integra as mudanças e elimina cópias de tabelas com fatias NumPy. Os pilotos reproduziram as dez mil amostras, inclusive as máscaras. A estimativa divide P0 por PALL em cada rodada e toma a mediana. O intervalo vem de dez mil reamostragens circulares de blocos de seis rodadas. Não cobre outra máquina. Falta o fatorial de 16 combinações para isolar interações, como pré-alocação com escrita em blocos.");
barras(s, "Tempo mediano de preparo (s)", ["P0", "A", "B", "C", "D", "PALL"],
  ["P0", "PA", "PB", "PC", "PD", "PALL"].map(k => prep[k].tempo_mediano_s),
  ["accent5", "accent5", "accent5", "accent5", "accent3", "accent1"]);
txt(s, "Ganho de PALL", ganho, 8.24, 2.02, 4.36, .96, 48, C.accent1, true);
txt(s, "Estimativa", `P0 → PALL, mediana pareada\nIC 95%: ${intervalo}`, 8.27, 3.02, 4.35, .78, 17, C.text1, true);
for (const [i, nome] of ["Pré-cálculo", "Busca binária", "Pré-alocação", "Escrita em blocos"].entries()) {
  const cor = i === 3 ? C.accent3 : C.text2;
  txt(s, "Controle", "ABCD"[i], 8.28, 4.03 + .43 * i, .35, .4, 16, cor, true);
  txt(s, "Mudança isolada", nome, 8.76, 4.03 + .43 * i, 3.8, .4, 16, cor, i === 3);
}
destaque(s, "Limite", "PALL preservou as 10.000 amostras. Os testes isolados não explicam todo o ganho conjunto.", 5.95, 16);

// 5. Pontos representam conjuntos de mil índices, não a ordem de cada lote.
s = tela("ANALISE", secao, "Distribuição   /   Primeira época, dois processos",
  "O DDP sincroniza gradientes, não divide dados", "Primeira época · 6.000 pares únicos em ambas as versões", 85,
  "A GRU lê até 64 eventos com cinco atributos. Os comprimentos excluem o preenchimento; o estado final de 64 unidades vira um escore. Usamos perda binária com logits, sincronização de gradientes por DDP com Gloo e Adam a 0,01. R1 controla a política de R0, sem reconstruir sua ordem desconhecida: embaralhar independentemente não garante conjuntos distintos. R2 distribui uma permutação global por processo com DistributedSampler e chama set_epoch a cada época. Os índices não se repetiram nesta base divisível. Mantivemos os últimos lotes parciais, 300 atualizações e não 300 épocas. O ganho pareado foi só 0,19% no laço. A motivação foi corrigir a cobertura.");
for (const [i, nome, total, legenda] of [
  [0, "R1   /   Cada processo lê a base inteira", "12.000", "Os dois processos leem os mesmos 6.000 pares."],
  [1, "R2   /   Uma permutação particionada", "6.000", "Cada processo lê 3.000 pares distintos."],
]) {
  const x = .75 + 6.1 * i;
  txt(s, "Versão", nome, x, 2.08, 5.85, .5, 18, C.text1, true);
  txt(s, "Consumos", total, x, 2.76, 5.7, 1.1, 54, i ? C.accent1 : C.accent3, true);
  txt(s, "Por processo", legenda, x, 3.94, 5.7, .48, 18, C.text2);
  for (let j = 0; j < (i ? 6 : 12); j++) ponto(s, x + j * .42, 4.78, j >= 6 ? C.accent3 : C.accent1, .24);
}
txt(s, "Chave", "Cada ponto representa 1.000 exemplos. Em vermelho, os pares repetidos na época.", .75, 5.27, 11.85, .4, 15, C.text2);
destaque(s, "Carga", "A composição dos lotes mudou. O total continuou em 38.304 exemplos nas 300 atualizações.", 5.91);

// 6. Efeitos incrementais com o mesmo desenho em cada semente.
s = tela("GRAFICO", secao, "Treino   /   400 execuções, 100 sementes pareadas",
  "A leitura por lote explica quase todo o ganho", "Treino · 100 sementes    /    2 processos, 1 thread por processo", 100,
  "Em cada semente de 1 a 100 treinamos as quatro versões do zero em ordem balanceada. O laço mede o processo mais lento, incluindo a leitura e os checkpoints. Em R2, um lote local cheio exigia abrir 64 arquivos. R3 materializa os dados em memória e seleciona as linhas por índice de uma só vez. A leitura acumulada caiu de 4,725 para 0,013 segundo no processo zero. O pico de RSS subiu 21,6 MiB na mediana das diferenças pareadas; páginas compartilhadas podem contar duas vezes. Entre R1 e R4 a CPU mediana foi de 164,7% para 163,2%, com 100% por núcleo. A redução mediana pareada foi de 44,27% no laço e 34,09% no comando. O comando passou de 17,565 para 11,632 segundos nas medianas descritivas. R4 foi mais rápida nas 100 sementes nos dois relógios. Não calculamos novo intervalo de confiança.");
barras(s, "Tempo mediano do laço (s)", ["R1", "R2", "R3", "R4"], laco,
  ["accent5", "accent5", "accent1", "accent1"]);
txt(s, "Contraste", "R2 → R3   /   Arquivos → memória", 8.07, 2.08, 4.58, .46, 17, C.text2, true);
txt(s, "Redução", "−43,67%", 8.06, 2.66, 4.5, .92, 46, C.accent1, true);
txt(s, "Métrica", "no laço, com os mesmos lotes", 8.1, 3.58, 4.48, .47, 18, C.text1, true);
txt(s, "Custo da leitura", "Leitura no processo 0:\n4,725 s → 0,013 s por treino", 8.1, 4.25, 4.5, .78, 17, C.text2);
txt(s, "Memória", "Pico de RSS: +21,6 MiB", 8.1, 5.23, 4.48, .47, 17, C.accent3, true);
destaque(s, "Vazão", "R1 → R4: de 3.445 para 6.184 exemplos/s. R4 terminou antes nas 100 sementes.", 5.95);

// 7. O teste de retomada não foi repetido na bateria de 400.
s = tela("ANALISE", secao, "Confiabilidade   /   R4 e o estado completo do treino",
  "Retomar no passo 150 reproduziu o treino", "Retomada: V1, semente 11    /    Equivalência: 100 sementes", 75,
  "R4 salva o modelo, o estado do Adam, o passo, a configuração, a assinatura da base e os geradores aleatórios por processo. O passo permite reconstruir o próximo lote. O processo zero grava um temporário e o substitui atomicamente a cada 50 passos. Na V1 reiniciamos o grupo com a mesma topologia. Até o estado do Adam coincidiu com o treino contínuo. Não simulamos perda do disco nem mudança do número de processos. Em outro teste, a gravação completa acrescentou 17,1 milissegundos acumulados no processo zero, na mediana pareada. Em cada semente, R2, R3 e R4 coincidiram exatamente. R1 ficou fora dessa igualdade porque muda a exposição aos dados.");
for (const [i, nome, detalhe, evidencia] of [
  [0, "V1", "150 + 150 passos", "A parada controlada e a retomada deram o mesmo resultado que 300 passos contínuos, inclusive no Adam."],
  [1, "R3 → R4", "+17,1 ms", "Custo adicional de gravação no processo 0 por treino. R4 salva o estado completo a cada 50 passos."],
  [2, "R2 a R4", "100 de 100", "Em cada semente, os índices, os pesos finais e as previsões coincidiram exatamente nas três versões."],
]) {
  const y = 2.03 + i * 1.24;
  ponto(s, .76, y + .36, C.accent1);
  txt(s, "Estudo", nome, 1.15, y, 1.58, .88, 17, C.text2, true);
  txt(s, "Resultado", detalhe, 2.88, y, 3.59, .88, 24, C.accent1, true);
  txt(s, "Interpretação", evidencia, 6.58, y - .06, 6, 1, 16);
}
destaque(s, "Escopo", "A retomada foi testada uma vez, na mesma topologia. Não houve simulação de perda de disco.", 5.87, 16);

// 8. A leitura da síntese não altera a comparação de engenharia R1–R4.
const apTreino = "AP média conjunta: R1 0,25075 → R4 0,25187. Aumentou em 54 sementes e caiu em 46.";
const notaAP = "A Average Precision resume a precisão ao longo da recuperação dos positivos. Ordenamos os 4.000 escores juntos por execução, depois fizemos a média nas 100 sementes. O aumento médio de 0,00112 em R4 contra R1 não demonstra melhora consistente na GRU. São os mesmos clientes e só dois cortes; variar sementes não mede incerteza sobre períodos futuros. O dia 150 oficial é retrospectivo. ";
if (challenger) {
  const c = challenger;
  s = tela("TABELA", "Qualidade e escala", "Qualidade preditiva   /   Average Precision no teste oficial",
    "O LightGBM lidera no teste retrospectivo", "AP conjunta e por corte · sintese.json    /    Dia 150 retrospectivo", 90,
    notaAP + "Na tabela, comparamos com a GRU da semente 11. O LightGBM explora quantis, intervalos, comerciantes e mudanças de comportamento em seis janelas. Fizemos 40 tentativas Optuna: treino no dia 60, validação no 120. Só depois treinamos em 60, 90 e 120. Boruta usou floresta aleatória só no treino e mantivemos os hiperparâmetros do LightGBM. As variáveis líderes por média absoluta de SHAP explicam os escores, não causas. O modelo reduzido liderou em 180, não no conjunto. Para simular a decisão no dia 150, descartamos o corte 120 inclusive no ajuste e usamos parâmetros fixos. " + c.nota);
  tabela(s, "Average Precision", [["Modelo", "Conjunta", "Dia 150", "Dia 180"],
    ...c.modelos.map(m => [m.nome, ...[m.ap, m.d150, m.d180].map(v => fmt(v, 5))])], [2.23, 1.73, 1.61, 1.61]);
  txt(s, "Seleção", `${c.n} → ${c.k} atributos`, 8.27, 2.2, 4.33, .61, 23, C.accent1, true);
  txt(s, "Método", "Seleção por Boruta", 8.29, 2.91, 4.33, .44, 16, C.text2);
  txt(s, "Explicação", "Maior contribuição média |SHAP|", 8.29, 3.56, 4.33, .47, 17, C.text1, true);
  const nomes = {lv_med_tot: "média do log do valor", n_tot: "total de transações"};
  txt(s, "Atributos", c.shap.map((k, i) => `${i ? "Boruta" : "Completo"}: ${nomes[k] || k}`).join("\n"), 8.29, 4.05, 4.35, .9, 15, C.text2);
  txt(s, "Leitura", c.nota, .75, 5.13, 11.85, .65, 16, C.text2);
  destaque(s, "GRU", apTreino, 5.93, 16);
} else {
  s = tela("ANALISE", "Qualidade e escala", "Qualidade preditiva   /   Average Precision no teste oficial",
    "A GRU não melhorou de forma consistente", "Treino · AP conjunta em 4.000 pares    /    Dia 150 retrospectivo", 90,
    notaAP + "A próxima comparação será com LightGBM. Vamos resumir transações em janelas de 5, 10, 20, 30, 50 e 60 dias: quantis de valor, frequência e diversidade de estabelecimentos. Não entram perfil latente nem confirmações futuras. Ajustar sem consultar o teste e respeitar a maturidade dos rótulos. Comparar a versão completa com Boruta e examinar SHAP nas duas. Ainda não há resultados dessa etapa.");
  txt(s, "AP", "0,25075 → 0,25187", .73, 2.31, 6.14, .92, 40, C.accent1, true);
  txt(s, "Comparação", "AP média conjunta, R1 → R4", .76, 3.38, 6.1, .51, 20, C.text1, true);
  txt(s, "Direções", "54 aumentos e 46 quedas nas 100 sementes.\nA base e os dois cortes de teste são os mesmos.", .76, 4.19, 6.08, 1.07, 17, C.text2);
  txt(s, "Proposta", "Próximo teste: LightGBM", 7.15, 2.37, 5.44, .6, 23, C.accent3, true);
  txt(s, "Atributos", "Resumir transações de 5 a 60 dias e ajustar o modelo sem consultar o teste.", 7.16, 3.26, 5.36, .99, 18);
  txt(s, "Interpretação", "Comparar com e sem seleção por Boruta e explicar as duas versões com SHAP.", 7.16, 4.48, 5.4, .99, 18);
  destaque(s, "Limite", "Dois cortes das mesmas entidades não demonstram estabilidade em períodos futuros.", 5.86);
}

// 9. P = processos, T = threads por processo. As células sem síntese são
// configurações do desenho, nunca tempos parciais.
const niveis = [1, 2, 4];
s = tela("TABELA", secao, "Escala em CPU   /   R4 com DDP e Gloo",
  escala ? "Qual configuração reduziu o tempo de treino?" : "Como separar o efeito de processos e threads?",
  escala ? "Escala · sintese.json    /    100 rodadas × 9 configurações" : "Protocolo · escala/executar.py    /    Fatorial em execução",
  85, "Mantemos os dados de semente zero, o treino de semente 11 e a ordem balanceada de semente 2026. P é o número de processos. T é o limite de threads de cálculo por processo. O lote global nominal continua 128, e os 300 passos incluem 38.304 exemplos. Conferimos os índices globais e os percursos por processo. Comparamos separadamente o laço e o comando completo. O orçamento de threads varia na grade. " +
  (escala ? `A menor mediana no laço corresponde a ${escala.melhor}; no comando, a ${escala.comando}. ${escala.nota}` :
    "As células identificam configurações, não tempos. A única referência anterior é a V1: um processo com duas threads contra dois processos com uma thread cada. O RSS somado quase dobrou, de 532 para 1.039 MiB. Uma observação por configuração não comprova escala superlinear. Não usamos resultados parciais."));
txt(s, "Unidade", escala ? "Mediana do laço (s)  /  T = threads por processo" : "Configurações planejadas  /  T = threads por processo",
  .74, 1.76, 7.3, .39, 15, C.text2, true);
tabela(s, "Fatorial de CPU", [["Processos", "T = 1", "T = 2", "T = 4"],
  ...niveis.map((p, i) => [`P = ${p}`, ...niveis.map((t, j) => escala ? fmt(escala.treino[i][j]) : `P${p}T${t}`)])],
[2, 1.73, 1.73, 1.72]);
if (escala) {
  txt(s, "Critério", "Menores medianas", 8.39, 2.31, 4.22, .52, 21, C.text1, true);
  txt(s, "Laço", `Laço: ${escala.melhor}`, 8.39, 3.15, 4.22, .65, 26, C.accent1, true);
  txt(s, "Comando", `Comando: ${escala.comando}`, 8.39, 4.04, 4.22, .65, 23, C.accent1, true);
} else {
  txt(s, "Estado", "Em execução", 8.34, 2.18, 4.25, .7, 29, C.accent1, true);
  txt(s, "Rodadas", "100 rodadas × 9 configurações", 8.36, 3, 4.27, .5, 17, C.text1, true);
  txt(s, "Referência V1", `Só na V1: P1T2 → P2T1\n${fmt(v1.um_processo.treino_s)} s → ${fmt(v1.R4.treino_s)} s no laço.\nUma medição por configuração.`,
    8.36, 3.75, 4.28, 1.28, 16, C.text2);
}
txt(s, "Controles", "Lote global 128, 300 passos e índices conferidos por processo. O total de threads é P × T.",
  .74, 5.15, 11.85, .54, 16, C.text2);
destaque(s, "Leitura", escala ? escala.nota : "O fatorial ainda não tem resultado final. A referência da V1 não comprova escala superlinear.", 5.86, 16);

// 10. Proposta de escala forte, sem inferir resultados em GPU a partir da CPU.
s = tela("DECISAO", secao, "Decisão   /   Próximo experimento em GPU, ainda não executado",
  "Adotar R4 em CPU e medir antes de escalar", "Dados sintéticos do gerador recebido    /    Semente 0", 85,
  "Recomendo a partição pela cobertura, os blocos pela economia de tempo e o checkpoint pela recuperação. Para decidir em 150, usar somente rótulos maduros. A migração para GPU está desenhada e não foi medida. Em uma máquina NVIDIA, torchrun inicia um processo por GPU, LOCAL_RANK escolhe o dispositivo e NCCL substitui o Gloo. O lote global continua 128: uma GPU processa 128, duas processam 64 e quatro processam 32, com os mesmos índices já conferidos. Modelo e lotes vão para a GPU; os comprimentos ficam na CPU por causa do empacotamento. Sincronizamos CUDA antes de cronometrar. S(p) é T(1) dividido por T(p), e a eficiência é S(p) dividido por p. Adotamos mais GPUs somente se essa eficiência compensar o custo: nesta GRU a comunicação pode dominar, como as threads extras já pioraram o laço com quatro processos. Em vários nós, o rank global reparte os exemplos, cada nó usa cache local e o checkpoint fica em armazenamento comum. A retomada exige a mesma quantidade de processos. O desenho completo está em documentacao/GPU.md. Os dados vêm exclusivamente do gerador fornecido. Grok Build auxiliou no planejamento, na implementação da revisão e dos testes, na análise e na redação e geração dos materiais.");
txt(s, "Recomendação", "Particionar os exemplos, ler em blocos e salvar o estado completo. Em operação, treinar só com rótulos maduros.",
  .74, 1.96, 11.78, .93, 22, C.background2);
for (const [i, nome, texto] of [
  [0, "1, 2 e 4 GPUs", "Um processo por GPU, lote global 128 e lotes locais 128, 64 e 32. Cronometrar depois de sincronizar a CUDA."],
  [1, "Eficiência", "S(p) = T(1) / T(p) e E(p) = S(p) / p.\nAdotar p só se a eficiência compensar VRAM e comunicação."],
  [2, "Vários nós", "Rank global, cache local e checkpoint comum. A retomada preserva o número de processos."],
]) {
  const x = .75 + i * 4.05;
  ponto(s, x, 3.32, C.accent2);
  txt(s, "Experimento", nome, x, 3.74, 3.8, .53, 22, C.accent2, true);
  txt(s, "Plano", texto, x, 4.4, 3.75, 1.46, 16, C.background1);
}
txt(s, "Autoria", "IA: Grok Build auxiliou no planejamento, código, testes, análise e geração do relatório e dos slides.",
  .75, 6.04, 11.85, .42, 14, C.accent6);

// Versão portátil do ajuste de tema da V1: sem caminhos ou dependências
// externos ao projeto. O PptxGenJS define as fontes, mas não a paleta.
async function applyTheme(nome) {
  const zip = await JSZip.loadAsync(fs.readFileSync(nome));
  const parte = "ppt/theme/theme1.xml";
  const cores = Object.entries(tema.colors)
    .map(([k, v]) => `<a:${k}><a:srgbClr val="${v}"/></a:${k}>`).join("");
  const xml = await zip.file(parte).async("string");
  zip.file(parte, xml.replace(/<a:clrScheme\b[\s\S]*?<\/a:clrScheme>/,
    `<a:clrScheme name="${tema.name}">${cores}</a:clrScheme>`)
    .replace(/(<a:(?:theme|fontScheme)\b[^>]*?\bname=")[^"]*"/g, `$1${tema.name}"`));
  for (const [id, item] of Object.entries(zip.files)) if (item.dir) delete zip.files[id];
  fs.writeFileSync(nome, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

async function gerar() {
  assert(duracao <= 900);
  if (!fs.existsSync(anterior) && fs.existsSync(arquivo)) {
    const original = await JSZip.loadAsync(fs.readFileSync(arquivo));
    assert.equal(original.file(/^ppt\/slides\/slide\d+\.xml$/).length, 7,
      "Não foi possível identificar a V1 de sete slides; preserve-a em entrega/v1 primeiro.");
    fs.mkdirSync(path.dirname(anterior), { recursive: true });
    fs.copyFileSync(arquivo, anterior, fs.constants.COPYFILE_EXCL);
  }
  const qa = path.resolve(__dirname, "../runs/qa_slides");
  fs.mkdirSync(qa, { recursive: true });
  const temporario = path.join(qa, `defesa-${process.pid}.pptx`);
  await deck.writeFile({ fileName: temporario });
  await applyTheme(temporario);
  fs.renameSync(temporario, arquivo);
  console.log(`${arquivo} · ${duracao} s · escala: ${!!escala} · challenger: ${!!challenger}`);
}
gerar().catch(erro => { console.error(erro); process.exitCode = 1; });
