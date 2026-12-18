// Material de discussão: os números vêm da mesma publicação usada pelo relatório.
const fs = require("node:fs");
const path = require("node:path");
const pptxgen = require("pptxgenjs");
const JSZip = require("jszip");
const pasta = path.resolve(__dirname, "../entrega");
const { resumo: r, execucoes: m, bootstrap: b } = require(path.join(pasta, "metricas.json"));
const fmt = (n, dec = 2) => n.toLocaleString("pt-BR", {
  minimumFractionDigits: dec, maximumFractionDigits: dec,
});
const tema = {
  name: "Sequências financeiras", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: {
    dk1: "102D30", lt1: "FFFFFF", dk2: "425E60", lt2: "E8F4F1",
    accent1: "007968", accent2: "8AE5C5", accent3: "BA472C", accent4: "FFBA89",
    accent5: "406676", accent6: "C6DBD5", hlink: "006554", folHlink: "704378",
  },
};

// O gerador escreve as fontes, mas usa a paleta padrão do Office no XML do tema.
async function applyTheme(arquivo, tema) {
  const zip = await JSZip.loadAsync(fs.readFileSync(arquivo));
  const nome = "ppt/theme/theme1.xml";
  const xml = await zip.file(nome).async("string");
  const cores = Object.entries(tema.colors)
    .map(([k, valor]) => `<a:${k}><a:srgbClr val="${valor}"/></a:${k}>`).join("");
  zip.file(nome, xml.replace(/<a:clrScheme\b[\s\S]*?<\/a:clrScheme>/,
    `<a:clrScheme name="${tema.name}">${cores}</a:clrScheme>`));
  // O pacote OOXML só precisa das partes; omitir entradas de diretório vazias.
  for (const [nomeParte, parte] of Object.entries(zip.files)) {
    if (parte.dir) delete zip.files[nomeParte];
  }
  fs.writeFileSync(arquivo, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

const deck = new pptxgen();
deck.layout = "LAYOUT_WIDE";
deck.author = "Case técnico 02";
deck.title = "Detecção de fraude: treino em CPU";
deck.theme = { headFontFace: tema.headFontFace, bodyFontFace: tema.bodyFontFace };
const C = deck.SchemeColor;
for (const escuro of [false, true]) {
  const tinta = escuro ? C.background1 : C.text1;
  const apoio = escuro ? C.accent2 : C.accent1;
  deck.defineSlideMaster({
    title: escuro ? "DESTAQUE" : "ANALISE",
    background: { color: escuro ? C.text1 : C.background1 },
    objects: [
      { placeholder: { options: { name: "assunto", type: "body", x: .75, y: .43, w: 11.8,
        h: .4, fontSize: 14, bold: true, margin: 0, color: apoio } } },
      { placeholder: { options: { name: "titulo", type: "title", x: .75, y: .94, w: 11.8,
        h: .92, fontSize: 36, bold: true, margin: 0, color: tinta } } },
      { text: { text: "DOCK     /     CASE 02      ·      Fonte: entrega/metricas.json", options: {
        x: .75, y: 6.78, w: 10, h: .25, fontSize: 11, margin: 0, color: apoio, isTextBox: true } } },
    ],
    slideNumber: { x: 12, y: 6.78, w: .55, h: .25, fontSize: 11, color: apoio, margin: 0 },
  });
}

let secao;
function slide(tema, titulo, notas, escuro = false) {
  if (secao !== tema) {
    secao = tema;
    deck.addSection({ title: secao });
  }
  const s = deck.addSlide({ masterName: escuro ? "DESTAQUE" : "ANALISE", sectionTitle: secao });
  s.addText(tema.toUpperCase(), { placeholder: "assunto" });
  s.addText(titulo, { placeholder: "titulo" });
  s.addNotes(notas);
  return s;
}

function texto(s, nome, valor, x, y, w, h, tamanho = 20, color = C.text1, bold = false) {
  s.addText(valor, { x, y, w, h, margin: 0, valign: "middle", fontSize: tamanho,
    color, bold, isTextBox: true, objectName: nome });
}

function ponto(s, x, y, d, color) {
  s.addShape(deck.ShapeType.ellipse, { x, y, w: d, h: d, objectName: "Evento",
    fill: { color }, line: { transparency: 100 } });
}

function grafico(s, titulo, categorias, valores) {
  s.addChart(deck.ChartType.bar, [{ name: "Segundos", labels: categorias,
    values: valores.map(v => Number(v.toFixed(2))) }], {
    x: .72, y: 2.15, w: 7.1, h: 3.95, barDir: "col", barGrouping: "clustered",
    chartColors: [tema.colors.accent1], showTitle: true, title: titulo,
    titleFontFace: "+mn-lt", titleFontSize: 17, titleColor: C.text1,
    showLegend: false, showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.00", dataLabelColor: C.text1, dataLabelFormatFontSize: 15,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 14, valAxisLabelFontSize: 11, valAxisMinVal: 0,
    valAxisMaxVal: Math.ceil(Math.max(...valores) * 1.25),
    catAxisLabelColor: C.text2, valAxisLabelColor: C.text2,
    catAxisLineShow: false, valAxisLineShow: false,
    valGridLine: { color: tema.colors.accent6, size: .5 }, catAxisGridLine: { style: "none" },
    objectName: titulo,
  });
}

let s = slide("Decisão", deck.title,
  "1 min. A tarefa é prever fraude nos próximos 30 dias. Começar pela decisão: usar blocos e corrigir a distribuição. A comparação ponta a ponta é descritiva, não uma estimativa de ganho preditivo.", true);
texto(s, "Aceleração", `${fmt(r.aceleracao_total)}×`, .75, 2.15, 5.3, 1.5, 76, C.accent2, true);
texto(s, "Comparação", `${fmt(r.original_s)} s para ${fmt(r.revisado_s)} s`, .8, 3.74, 6, .65, 25, C.background1);
texto(s, "Escopo", "Geração, preparo e treino com avaliação.\nUma execução de referência por versão.",
  .8, 4.65, 6.2, 1.14, 18, C.background2);
for (let i = 0; i < 5; i++) ponto(s, 7.35 + .9 * i, 2.6, .36, i < 3 ? C.accent2 : C.accent4);
texto(s, "Protocolo", "5 cortes temporais\n2.000 entidades\n300 atualizações da GRU", 7.35, 3.42, 5, 2, 24, C.background1, true);

s = slide("Protocolo", "Que rótulos existiam no dia 150?",
  "2 min. O alvo olha os 30 dias seguintes e há até 21 dias de atraso. No dia 150, ainda não temos o alvo completo do corte 120. Distinguir esse risco de uma feature que usa o futuro. O teste de 180 já pode usar todos os cortes.");
texto(s, "Janela", "Evento futuro em 30 dias + até 21 dias para confirmação", .78, 2, 11.8, .6, 21);
for (const [i, dia, legenda] of [[0, 120, "Corte de treino"], [1, 150, "Primeiro teste"], [2, 171, "Rótulo maduro"], [3, 180, "Segundo teste"]]) {
  const x = .8 + 3.05 * i;
  const cor = i === 1 ? C.accent3 : C.accent1;
  ponto(s, x, 3.02, .23, cor);
  texto(s, legenda, String(dia), x, 3.4, 2.65, .9, 46, cor, true);
  texto(s, "Dia", legenda, x, 4.4, 2.8, .5, 18, C.text2);
}
texto(s, "Política", "Para prever em 150, treinar em 60 e 90. Para prever em 180, incluir 120.",
  .8, 5.48, 11.8, .78, 21, C.text1, true);

s = slide("Distribuição", "DDP sincroniza gradientes, não índices",
  "2 min. R1 reconstrói duas permutações completas independentes. Não são necessariamente os mesmos lotes. R2 usa uma única permutação global, particionada por rank. Em tamanhos ímpares, medir o preenchimento. Fixar 300 atualizações, não o número de épocas.");
for (const [i, chave, rotulo] of [[0, "R1", "R1   /   Permutações independentes"], [1, "R2", "R2   /   Partição por processo"]]) {
  const x = .8 + i * 6.2;
  texto(s, "Versão", rotulo, x, 2.28, 5.75, .5, 18, C.text2, true);
  texto(s, "Observações", fmt(m[chave].epoca_0.consumidos, 0), x, 2.94, 5, 1.13, 58,
    i ? C.accent1 : C.accent3, true);
  texto(s, "Cobertura", `exemplos para ${fmt(m[chave].epoca_0.unicos, 0)} pares únicos`, x, 4.15, 5.55, .6, 19);
  for (let j = 0; j < m[chave].epoca_0.consumidos / 1000; j++) {
    ponto(s, x + .42 * j, 5.07, .24, j >= 6 ? C.accent3 : C.accent1);
  }
}
texto(s, "Unidade", "Primeira época, dois processos. Cada ponto representa 1.000 pares. Em vermelho, repetições.", .8, 5.85, 11.7, .53, 17, C.text2);

s = slide("Desempenho", "Ler em blocos reduz a espera por lote",
  "2 min. A causa é mais bem investigada com R2 e R3: mesmas seeds e mesmos lotes. O preparo faz uma ordenação e buscas binárias. A revisão materializa o split por processo, portanto o custo de RAM não é constante com a escala.");
grafico(s, "Tempo mediano do laço de treino (s)", ["R2 · arquivos", "R3 · blocos", "R4 · retomável"],
  ["R2", "R3", "R4"].map(v => r[v].treino_s.mediana));
texto(s, "Leitura", "Leitura no processo 0", 8.28, 2.48, 4.3, .5, 20, C.text2, true);
texto(s, "Comparação", `${fmt(m.R2.ranks[0].leitura_s, 3)} s → ${fmt(m.R3.ranks[0].leitura_s, 3)} s`,
  8.28, 3.15, 4.5, .76, 27, C.accent1, true);
texto(s, "Limite", "R2 versus R3, semente 11.\nO custo de manter o conjunto em memória cresce por processo.",
  8.28, 4.16, 4.25, 1.55, 17);
texto(s, "Sementes", "Barras: sementes 11, 22 e 33. Tempo do processo mais lento, com checkpoints.", .8, 6.1, 11.8, .4, 14, C.text2);

s = slide("Validação", "O que permaneceu igual na revisão?",
  "2 min. Os blocos preservaram os atributos e rótulos originais. R2, R3 e R4 são equivalentes para cada seed, mas não esperamos igualdade entre R1 e R2. O teste de recuperação reinicia os processos com a mesma topologia, sem simular perda de disco.");
for (const [i, numero, titulo, detalhe] of [
  [0, "01", "10.000 amostras", "Índices, tensores, máscaras, comprimentos e alvos iguais aos originais."],
  [1, "02", "Três sementes", "R2, R3 e R4: mesma ordem dos lotes, pesos e previsões em cada semente."],
  [2, "03", "150 + 150 passos", "Retomada idêntica aos 300 passos contínuos, inclusive no estado do Adam."],
]) {
  const y = 2.13 + 1.39 * i;
  ponto(s, .82, y + .3, .2, C.accent1);
  texto(s, "Teste", numero, 1.25, y, .83, .8, 26, C.accent1, true);
  texto(s, "Critério", titulo, 2.35, y, 3.65, .8, 21, C.text1, true);
  texto(s, "Evidência", detalhe, 6.22, y - .06, 6.2, .97, 17, C.text2);
}

s = slide("Validação", "A evidência de ganho é computacional",
  "2 min. AP é Average Precision nos logits, não área trapezoidal. A versão operacional de 150 exclui 120 e ajusta de novo a normalização. O bootstrap reamostra entidades, mantendo ambos os cortes juntos. Não é um teste formal de equivalência nem cobre períodos futuros.");
texto(s, "AP", "Average Precision por corte   /   semente 11", .8, 2.12, 11.7, .57, 20, C.text2);
for (const [i, titulo, ap] of [[0, "150 retrospectivo", m.R4.cortes["150"].ap],
  [1, "150 operacional", m.T150.ap], [2, "180 operacional", m.R4.cortes["180"].ap]]) {
  const x = .8 + 4 * i;
  ponto(s, x, 3, .19, i ? C.accent1 : C.accent3);
  texto(s, "Corte", titulo, x + .34, 2.8, 3.6, .55, 18, C.text1);
  texto(s, "Valor AP", fmt(ap, 4), x, 3.41, 3.8, 1, 40, C.accent1, true);
}
texto(s, "Diferença", `AP oficial conjunta, R4 menos R1: ${fmt(b.delta_ap, 5)}   |   IC 95%: ${fmt(b.ic95[0], 5)} a ${fmt(b.ic95[1], 5)}`,
  .8, 5, 11.9, .64, 19, C.text1, true);
texto(s, "Método", "Bootstrap pareado por entidade, 2.000 reamostragens. Incerteza condicional aos modelos e datas.", .8, 5.81, 11.8, .56, 16, C.text2);

s = slide("Próximos experimentos", "O que falta medir antes de escalar?",
  "2 min. Uma medição por configuração é insuficiente para afirmar escala superlinear. Repetir com 1 e 2 processos mantendo duas threads no total. Em GPU, usar torchrun, LOCAL_RANK, NCCL, dados fixados e eventos CUDA. Em vários nós, rank global, rede, cache local e checkpoint compartilhado. Reservar dois minutos para perguntas.", true);
texto(s, "Escala", `${fmt(r.aceleracao_2_processos)}×`, .75, 2.35, 5.2, 1.35, 62, C.accent2, true);
texto(s, "CPU", "Dois processos contra um em CPU.\nLote global 128, duas threads no total.\nUma medição por configuração.",
  .8, 3.95, 5.65, 1.83, 18, C.background1);
for (const [i, acao] of [
  [0, "Repetir em CPU e separar comunicação de cálculo no profiler."],
  [1, "Medir 1, 2 e 4 GPUs: vazão, memória, transferências e sincronização."],
  [2, "Validar em novas datas e comparar a GRU com uma referência tabular."],
]) {
  const y = 2.22 + i * 1.31;
  ponto(s, 6.56, y + .35, .19, C.accent2);
  texto(s, "Próximo teste", acao, 7.05, y, 5.45, .97, 18, C.background1);
}

async function gerar() {
  const arquivo = path.join(pasta, "apresentacao.pptx");
  await deck.writeFile({ fileName: arquivo });
  await applyTheme(arquivo, tema);
}
gerar().catch(erro => { console.error(erro); process.exitCode = 1; });
