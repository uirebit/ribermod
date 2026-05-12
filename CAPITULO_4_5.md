# Capítulos 4 y 5 — borrador para la memoria del TFM

> **Nota de uso.** Este fichero contiene el texto propuesto para los apartados
> 4.1, 4.2 y 4.3 (Capítulo 4, *Desarrollo específico de la contribución*) y 5.1
> y 5.2 (Capítulo 5, *Conclusiones y trabajo futuro*), redactado para encajar
> con los capítulos 1–3 ya validados. Las tablas están en Markdown; al pasarlas
> al `.docx` conviene aplicar el estilo de tabla y los pies de tabla habituales
> de UNIR. La numeración de figuras continúa en *Figura 3* y la de tablas en
> *Tabla 8* (el documento actual llega hasta *Figura 2* y *Tabla 7*).
>
> Los números de la evaluación (apartado 4.3) provienen de `scripts/run_ablation_study.py`.
> Las **seis configuraciones basadas en Tesseract** se evaluaron sobre el *split*
> de test completo (**347 documentos**; salida en `results/runs/ablation_347/`).
> Las **cuatro configuraciones basadas en EasyOCR** no pudieron ejecutarse sobre
> el *split* completo en el entorno disponible —EasyOCR (PyTorch) agota la RAM
> (~7,7 GB) tras unos 150–180 documentos y el proceso es eliminado por el sistema
> operativo (OOM)—, por lo que se reportan sobre el subconjunto de los **primeros
> 100 documentos** (`results/runs/ablation_100/`). Esa diferencia de coste de
> recursos entre Tesseract y EasyOCR se comenta como hallazgo en los apartados
> 4.3.3 y 5.1; en las tablas, la columna *N* indica el tamaño de muestra de cada
> fila. Si se dispusiera de más RAM (o de GPU), bastaría reejecutar el barrido
> sobre los 347 y regenerar las tablas a partir del nuevo `ablation_results.csv`.

---

## 4. Desarrollo específico de la contribución

Este capítulo describe el sistema construido en respuesta a los objetivos
específicos del Capítulo 3: la identificación de requisitos que guió el diseño
(apartado 4.1, vinculado al OE1), la herramienta software resultante —su
arquitectura, sus contratos de interfaz, sus módulos y su instrumentación—
(apartado 4.2, vinculado al OE2) y la evaluación experimental sobre el conjunto
SROIE, incluido el estudio de ablación (apartado 4.3, vinculado a los OE3 y
OE4). El código fuente, los ficheros de configuración y los resultados se
publican en el repositorio referenciado en el Anexo A.

### 4.1. Identificación de requisitos

El sistema —denominado **`ribermod`**— se especificó a partir del objetivo
general y de los cuatro objetivos específicos. Los requisitos se agrupan en
funcionales (qué debe hacer el sistema) y no funcionales (con qué cualidades),
y cada uno se traza a su origen.

**Tabla 8. Requisitos funcionales del sistema.**

| Id | Requisito | Origen |
|----|-----------|--------|
| RF1 | El sistema procesa un documento de entrada (imagen JPG/PNG/TIFF; PDF como punto de extensión) y produce, para cada uno de los cuatro campos de SROIE —empresa, dirección, fecha, total—, un valor extraído o la ausencia explícita del mismo. | OE1, alcance |
| RF2 | El procesamiento se organiza en cuatro etapas secuenciales —ingestión, OCR, normalización y análisis semántico— ejecutables de forma encadenada (pipeline completo) o aislada (cada etapa por separado). | OE1 |
| RF3 | Cada etapa lee y escribe exactamente un tipo de documento intermedio en formato JSON, conforme a un esquema publicado, de modo que la salida de cualquier etapa es inspeccionable y reutilizable. | OE1, OE2 |
| RF4 | La implementación concreta de cada etapa se selecciona por nombre desde un fichero de configuración YAML, sin modificar código; el catálogo de implementaciones disponibles se mantiene en un registro central. | OE1, OE2 |
| RF5 | La etapa de OCR ofrece al menos dos motores intercambiables (Tesseract y EasyOCR) y normaliza la confianza de cada palabra al intervalo [0, 1] con independencia de la escala nativa del motor. | OE2, ADR-002 |
| RF6 | La etapa de normalización aplica transformaciones deterministas activables individualmente (limpieza de espacios, corrección de artefactos OCR, homogeneización de importes monetarios) y registra en cada segmento la lista de transformaciones aplicadas. | OE2, OE3 (ablación) |
| RF7 | La etapa de análisis semántico ofrece varias estrategias intercambiables: una basada en reglas/expresiones regulares, una basada en NER con spaCy y una basada en NER con un modelo preentrenado de Hugging Face Transformers; queda reservada la integración de un extractor generativo basado en LLM. | OE2, §3.3.4 |
| RF8 | El sistema calcula y reporta métricas por etapa: tasa de éxito de ingestión; CER y WER de OCR (página completa y alineado por regiones); variación de CER/WER por la normalización; y precisión, cobertura y F1 por campo y agregado en el análisis semántico. | OE3 |
| RF9 | Un único experimento queda completamente especificado por su fichero YAML; el sistema permite ejecutar un barrido de configuraciones (estudio de ablación) y consolidar los resultados en un fichero tabular. | OE3 |

**Tabla 9. Requisitos no funcionales del sistema.**

| Id | Requisito | Origen |
|----|-----------|--------|
| RNF1 | *Modularidad / sustituibilidad*: añadir una implementación nueva a una etapa exige una sola alta en el registro y, opcionalmente, un fichero YAML que la referencie; ninguna otra etapa se modifica. | OE1, Parnas (1972) |
| RNF2 | *Trazabilidad y reproducibilidad*: todo *run* persiste sus artefactos intermedios bajo `data/intermediate/<run_id>/<etapa>/<doc>.json`, y la configuración exacta de cada etapa se registra en los metadatos de su salida; el código se versiona con Git. | OE2, Sculley et al. (2015) |
| RNF3 | *Independencia del núcleo respecto de dependencias pesadas*: el paquete base se instala sin Tesseract, EasyOCR, spaCy ni Transformers; cada motor o modelo se instala como *extra* opcional y se importa de forma diferida. | OE2 |
| RNF4 | *Inmutabilidad de los contratos*: los documentos intermedios son objetos Pydantic congelados (`frozen`), de modo que una etapa no puede mutar la salida de otra. | OE1, OE2 |
| RNF5 | *Verificabilidad*: el sistema dispone de pruebas unitarias sobre los módulos críticos (contratos, configuración, orquestador, normalización, extractor de reglas, métricas) y una prueba de integración extremo a extremo; la cobertura sobre esos módulos es ≥ 70 %. | OE2 |
| RNF6 | *Portabilidad*: el sistema se ejecuta en Python ≥ 3.10 sobre CPU, sin requerir GPU. | §3.3.4 |
| RNF7 | *Privacidad / ética*: la evaluación usa exclusivamente el conjunto público SROIE, sin datos personales; el sistema no envía documentación a servicios de terceros en ninguna de sus configuraciones por defecto. | §3.3.5, ADR-002 |

### 4.2. Descripción de la herramienta software desarrollada

`ribermod` es una biblioteca y aplicación de línea de comandos en Python que
materializa la arquitectura modular descrita en el Capítulo 3. Esta sección
describe su organización, el mecanismo de modularidad, los contratos entre
etapas, las implementaciones desarrolladas para cada una y la instrumentación
de evaluación.

#### 4.2.1. Organización del repositorio

El proyecto sigue las convenciones habituales de un paquete Python con
*layout* `src/`:

```
src/ribermod/
  contracts/        modelos Pydantic de los contratos JSON entre etapas
  ingestion/        etapa 1: carga y preparación del documento
  ocr/              etapa 2: motores de extracción de texto (Tesseract, EasyOCR)
  normalization/    etapa 3: limpieza y homogeneización del texto
  semantic/         etapa 4: extracción de campos (reglas, spaCy NER, Transformers NER)
  metrics/          CER/WER y precisión/cobertura/F1 por campo
  config/           carga de configuración YAML y registro de implementaciones
  orchestrator.py   ejecución del pipeline completo con persistencia de intermedios
  cli.py            interfaz de línea de comandos

docs/               architecture.md, ADRs y esquemas JSON (uno por contrato)
configs/            ficheros YAML por experimento (incluye configs/ablation/)
tests/              pruebas unitarias y de integración
scripts/            utilidades (descarga/conversión del dataset, evaluación rápida, ablación)
```

#### 4.2.2. Mecanismo de modularidad

Cada etapa se define mediante una **clase base abstracta** (`base.py` en su
subpaquete) que fija la interfaz —un único método de transformación que recibe
el contrato de entrada y devuelve el de salida— y una clase de configuración.
Las implementaciones concretas heredan de esa base y se dan de alta en el
diccionario `REGISTRY` de `config/pipeline_config.py`, indexadas por una cadena
identificadora. Un `PipelineConfig` se carga desde un YAML que indica, para
cada etapa, qué implementación instanciar y qué configuración pasarle; el
método de fábrica correspondiente valida que la implementación existe y que es
subclase de la base esperada antes de construirla. Añadir, por ejemplo, un
nuevo motor de OCR consiste en (i) crear la clase que hereda de `OcrEngine`,
(ii) registrarla en `REGISTRY["ocr"]` y (iii) referenciarla desde un YAML con
`type: <nombre>`; ninguna otra etapa cambia (RNF1). Esta es la materialización
del principio de ocultación de información de Parnas (1972): cada módulo
encapsula una decisión susceptible de cambiar —qué motor de OCR, qué reglas de
normalización, qué técnica de extracción— tras una interfaz estable.

#### 4.2.3. Contratos entre etapas

Entre cada par de etapas, los datos fluyen como un documento JSON validado, con
dos artefactos mantenidos en paralelo: un esquema JSON (Draft-07) en
`docs/schemas/` para validación en disco y un modelo Pydantic en
`src/ribermod/contracts/` para validación en memoria. Los modelos son
inmutables (`frozen`, RNF4). Esta es la materialización del patrón *pipes and
filters* (Hohpe y Woolf, 2003): las etapas son filtros independientes que se
comunican por representaciones intermedias estandarizadas.

**Tabla 10. Contratos de interfaz entre etapas.**

| Etapa | Entrada | Salida | Contenido relevante de la salida |
|-------|---------|--------|----------------------------------|
| Ingestión | fichero (JPG/PNG/PDF) | `IngestedDocument` | páginas con ruta de imagen, dimensiones y, para PDF con capa de texto, el texto nativo (enrutado para saltar el OCR) |
| OCR | `IngestedDocument` | `OcrOutput` | texto íntegro por página y palabras con *bounding box* y confianza normalizada a [0, 1]; metadatos del motor y su configuración |
| Normalización | `OcrOutput` | `NormalizedText` | texto limpio agrupado en segmentos (líneas), cada uno con su *bbox* original, su confianza media y `corrections_applied` (la lista de transformaciones aplicadas, palanca del estudio de ablación) |
| Análisis semántico | `NormalizedText` | `SemanticOutput` | diccionario de campos extraídos (`value`, `confidence`, `extraction_method` ∈ {`regex`, `ner`, `llm`, `heuristic`}) y, opcionalmente, una lista de entidades nombradas |

La normalización de la confianza en el contrato `OcrOutput` resuelve en un
único punto la divergencia de escalas entre motores (Tesseract devuelve 0–100;
EasyOCR, 0–1), de modo que las etapas posteriores son agnósticas al motor
empleado (RF5).

#### 4.2.4. Implementaciones por etapa

**Ingestión.** `ImageIngester` carga documentos de imagen única (el caso de
SROIE): lee la imagen, registra sus dimensiones y la envuelve en un
`IngestedDocument` sin preprocesado. `PdfIngester` queda como punto de
extensión documentado para PDF con capa de texto (renderizado de páginas y
detección de texto nativo).

**OCR.** Dos motores intercambiables, ambos como *extra* opcional (RNF3):
`TesseractEngine` (vía `pytesseract`; configuración por defecto `--oem 3 --psm
6`, con `psm 3` y otras variantes como configuraciones de ablación) y
`EasyOcrEngine` (modelo profundo sobre PyTorch). EasyOCR no devuelve estructura
de líneas, por lo que el adaptador la reconstruye agrupando palabras por
proximidad vertical de sus centros, condición necesaria para que la
normalización posterior produzca un texto legible por líneas y para que los
extractores basados en anclas funcionen. `paddleocr` figura como tercer hueco
reservado en el contrato y el ADR-002, no implementado en esta iteración.

**Normalización.** `RuleBasedNormalizer` agrupa las palabras de cada página en
segmentos de línea (usando el identificador de línea del OCR) y aplica, de
forma activable individualmente por configuración: `whitespace_fix` (colapso de
espacios múltiples y recorte), `ocr_artifact_fix` (sustitución de confusiones
letra↔dígito —`O→0`, `l→1`, `S→5`, `B→8`, `Z→2`— únicamente dentro de
*tokens* inequívocamente numéricos, de modo que no altera identificadores
alfanuméricos como números ROC/GST) y `currency_normalize` (homogeneización de
importes a la forma canónica `<entero>.<2 decimales>`, eliminando el token o
símbolo de moneda y los separadores de millares). Cada transformación efectiva
se anota en `corrections_applied`, lo que permite al estudio de ablación medir
su efecto. `LlmBasedNormalizer` queda como alternativa reservada (corrección de
artefactos basada en un modelo de lenguaje).

**Análisis semántico.** Tres estrategias intercambiables más un hueco
reservado:

- `RegexExtractor` (`extraction_method` = `regex`/`heuristic`): extracción
  basada en anclas y expresiones regulares ajustadas al dominio de SROIE.
  Localiza la línea de la empresa mediante firmas habituales (`SDN BHD`,
  `ENTERPRISE`, `TRADING`, etc.), detiene la búsqueda en cabeceras de cliente
  (`Bill To:`, `Invoice To:`…), recoge las líneas de dirección hasta el primer
  terminador (teléfono, fax, `TAX INVOICE`…), toma la fecha con patrones
  numéricos y de mes abreviado, y obtiene el total priorizando las líneas
  `GRAND TOTAL` / `TOTAL AMOUNT` sobre `TOTAL`, ignorando subtotales, totales
  de IVA, recuentos de artículos y descuentos, y prefiriendo la última
  coincidencia (el total real aparece al final del ticket).
- `SpacyNerExtractor` (`extraction_method` = `ner`): mapea las entidades de
  `en_core_web_sm` a los campos de SROIE con heurísticas adaptadas a las
  etiquetas que el modelo produce realmente sobre texto OCR de tickets (la
  empresa a partir de la primera entidad `ORG` de la cabecera; la dirección a
  partir de entidades `GPE`/`LOC`/`FAC` entre la línea de la empresa y la
  primera línea de contacto; la fecha mediante patrón numérico —único recurso a
  regex que se permite, porque spaCy etiqueta con frecuencia las fechas de los
  tickets como `LAW`/`TIME`—; el total a partir de la última entidad
  `MONEY`/`CARDINAL` con formato monetario), sin recursos de respaldo basados
  en reglas para empresa y dirección, de modo que sus fallos reflejan el
  comportamiento real del NER y no un parche.
- `TransformersNerExtractor` (`extraction_method` = `ner` para empresa y
  dirección, `heuristic` para fecha y total): emplea un modelo de
  token-classification preentrenado de Hugging Face (`dslim/bert-base-NER` por
  defecto), **sin ajuste fino**, en línea con la decisión metodológica de
  priorizar modelos preentrenados (riesgo 2 del apartado 3.3.7). El juego de
  etiquetas CoNLL-2003 (`PER`, `ORG`, `LOC`, `MISC`) no incluye `DATE` ni
  `MONEY`, por lo que esos dos campos recurren a los mismos patrones
  deterministas que el extractor de reglas. Es de esperar —y se reporta como
  tal— un rendimiento inferior al del extractor de reglas: el modelo está
  entrenado sobre texto periodístico, no sobre tickets, lo que cuantifica la
  baja transferibilidad de un NER de propósito general al dominio documental y
  motiva el ajuste fino como línea futura.
- `LlmExtractor`: hueco reservado para un extractor generativo basado en LLM en
  régimen *zero-shot*/*few-shot*; no implementado en esta iteración.

**Tabla 11. Catálogo de implementaciones registradas por etapa.**

| Etapa | Clave de registro | Clase | Dependencia (extra) | Estado |
|-------|-------------------|-------|---------------------|--------|
| ingestion | `image_ingester` | `ImageIngester` | — | implementado |
| ingestion | `pdf_ingester` | `PdfIngester` | `[pdf]` | reservado |
| ocr | `tesseract` | `TesseractEngine` | `[tesseract]` + binario | implementado |
| ocr | `easyocr` | `EasyOcrEngine` | `[easyocr]` | implementado |
| normalization | `rule_based` | `RuleBasedNormalizer` | — | implementado |
| normalization | `llm_based` | `LlmBasedNormalizer` | — | reservado |
| semantic | `regex_extractor` | `RegexExtractor` | — | implementado |
| semantic | `spacy_ner` | `SpacyNerExtractor` | `[spacy]` + modelo | implementado |
| semantic | `transformers_ner` | `TransformersNerExtractor` | `[transformers]` + modelo | implementado |
| semantic | `llm_extractor` | `LlmExtractor` | — | reservado |

#### 4.2.5. Orquestación, persistencia y trazabilidad

`PipelineOrchestrator` ejecuta las cuatro etapas en secuencia para un documento
y escribe la salida de cada una en `data/intermediate/<run_id>/<etapa>/<doc>.json`
(RNF2). Esto habilita tres propiedades prácticas: cualquier artefacto intermedio
es directamente inspeccionable; cualquier etapa puede re-ejecutarse sobre una
entrada previamente persistida (lo demuestra `scripts/run_single_module.py`,
respuesta operativa a la pregunta de defensa «¿cómo ejecuto solo el módulo de
normalización?»); y, durante el desarrollo, solo es necesario re-ejecutar las
etapas cambiadas. Cada salida registra además en sus metadatos el nombre,
versión y configuración exacta de la implementación que la produjo, lo que junto
con los YAML versionados aporta la provenance recomendada por Sculley et al.
(2015). La interfaz de línea de comandos `ribermod` expone los subcomandos
`run` (pipeline sobre un documento) y, para la evaluación, los *scripts*
`scripts/quick_eval.py` (tabla rápida por campo sobre los primeros N documentos)
y `scripts/run_ablation_study.py` (barrido completo de configuraciones con
métricas por etapa y CSV consolidado).

#### 4.2.6. Métricas y verificación

El módulo `metrics/` implementa, en Python puro y sin dependencias opcionales:
CER y WER por documento y por corpus (vía distancia de Levenshtein) en
`ocr_metrics.py`; y precisión, cobertura y F1 por campo, con función de
comparación configurable —`exact_match`, `normalized_match`, `numeric_match`,
`fuzzy_match` (Levenshtein normalizado para cadenas largas y ruidosas) y
`date_match` (comparación por valor de calendario tolerante al formato)— y
`macro_f1` para la media no ponderada, en `semantic_metrics.py`. La suite de
pruebas (`tests/`) contiene pruebas unitarias de cada módulo con entradas
sintéticas que respetan los contratos (sin requerir binarios externos) y una
prueba de integración extremo a extremo que ejercita el orquestador con un motor
de OCR simulado, verificando el cableado y la persistencia de los intermedios.
La cobertura sobre los módulos críticos (contratos, configuración, orquestador,
normalización, extractor de reglas y métricas) es del 100 % en la mayoría de
ellos y superior al 70 % en todos (RNF5); la cobertura es menor en los
adaptadores de Tesseract, EasyOCR y spaCy porque dependen de binarios y modelos
externos y solo se ejercitan en la evaluación experimental.

**Tabla 12. Materialización de los fundamentos de ingeniería del software.**

| Principio | Fuente | Dónde se materializa |
|-----------|--------|----------------------|
| Ocultación de información | Parnas (1972) | clases base abstractas + `config` por etapa + `REGISTRY` |
| *Pipes and filters* | Hohpe y Woolf (2003) | orquestador + ficheros JSON intermedios + contratos Pydantic congelados |
| Mitigación de deuda técnica en ML | Sculley et al. (2015) | contratos versionados, métricas por etapa, configuración explícita por YAML, provenance en metadatos |

### 4.3. Evaluación

#### 4.3.1. Protocolo experimental

La evaluación se realiza sobre el *split* de test de la versión redistribuida de
SROIE (`rth/sroie-2019-v2`, 347 documentos). Las configuraciones basadas en
Tesseract se evalúan sobre los 347 documentos; las basadas en EasyOCR, sobre los
primeros 100 (limitación de memoria del entorno, ver la nota inicial y el
apartado 4.3.3). Cada documento se procesa con `scripts/run_ablation_study.py`,
que para cada configuración recorre los documentos, persiste todos los
intermedios y compara contra el ground truth del dataset:

- **Ingestión.** Tasa de éxito = documentos procesados sin error / documentos
  totales.
- **OCR.** CER y WER «de página completa» (transcripciones de las regiones del
  ground truth unidas por salto de línea frente al texto íntegro del OCR) y CER
  y WER «alineados por regiones» (cada región del ground truth se empareja con
  las palabras del OCR cuyo *bounding box* solapa más con la región, y el error
  se agrega sobre las regiones del ground truth). El segundo es la cifra de
  referencia de calidad de OCR porque factoriza los desajustes de orden de
  lectura a nivel de página; aun así, ambos son más estrictos que el protocolo
  oficial de SROIE Task-1, que evalúa regiones detectadas con un emparejamiento
  por IoU sobre sistemas con detección y preprocesado dedicados.
- **Normalización.** CER/WER de página completa sobre el texto *normalizado* y
  su diferencia respecto al CER/WER sobre el texto del OCR (negativa = la
  normalización redujo el error).
- **Análisis semántico.** Precisión, cobertura y F1 por campo (empresa,
  dirección, fecha, total) y media (`macro_f1`), comparando los campos extraídos
  con `key/<id>.json`. La comparación es específica por campo: `fuzzy_match`
  (tolerancia 0,15) para empresa, `fuzzy_match` (0,20) para dirección,
  `date_match` para fecha y `numeric_match` (con limpieza de símbolos de moneda
  del ground truth) para total. Un campo predicho incorrectamente cuenta como
  falso positivo *y* falso negativo, criterio conservador habitual.

Las configuraciones evaluadas conforman una rejilla en la que se varía un
factor a la vez respecto de la configuración de referencia `baseline`
(Tesseract `psm 6` + normalización solo de espacios + extractor de reglas):

**Tabla 13. Configuraciones del estudio de ablación.** (*N* = documentos evaluados; ver nota inicial.)

| Configuración | OCR | Normalización | Análisis semántico | Factor que aísla | N |
|---------------|-----|---------------|--------------------|------------------|---|
| `baseline` | Tesseract `psm 6` | espacios | reglas | referencia | 347 |
| `ablation/no_normalization` | Tesseract `psm 6` | ninguna | reglas | normalización (vs. ninguna) | 347 |
| `ablation/normalization_full` | Tesseract `psm 6` | espacios + artefactos + moneda | reglas | normalización (vs. completa) | 347 |
| `ablation/tesseract_psm3` | Tesseract `psm 3` | espacios | reglas | modo de segmentación de Tesseract | 347 |
| `tesseract_spacy` | Tesseract `psm 6` | espacios | spaCy NER | extractor (reglas → spaCy) | 347 |
| `tesseract_transformers` | Tesseract `psm 6` | espacios | Transformers NER | extractor (reglas → Transformers) | 347 |
| `easyocr_baseline` | EasyOCR | espacios | reglas | motor de OCR | 100 |
| `easyocr_spacy` | EasyOCR | espacios | spaCy NER | OCR × extractor | 100 |
| `easyocr_transformers` | EasyOCR | espacios | Transformers NER | OCR × extractor | 100 |
| `strong` | EasyOCR | espacios + artefactos + moneda | reglas | mejor combinación | 100 |

#### 4.3.2. Resultados de ingestión

`ImageIngester` carga la imagen, registra sus dimensiones y la envuelve en el
contrato sin preprocesado. Sobre los 347 documentos del *split* de test la tasa
de éxito de ingestión es del **100 %** (0 fallos), y tampoco se produce ningún
fallo de *pipeline* en las etapas posteriores en ninguna de las configuraciones
basadas en Tesseract. (Las configuraciones basadas en EasyOCR completan sin error
los 100 documentos sobre los que se evaluaron; el único fallo observado en todo
el estudio es la imposibilidad de ejecutar EasyOCR sobre los 347 documentos por
agotamiento de memoria —no es un fallo de un documento concreto sino del proceso
completo, ver 4.3.3.) En conjunto, el cuello de botella del sistema no está en la
carga del documento sino en el OCR y, sobre todo, en la extracción semántica.

#### 4.3.3. Resultados de OCR y de la etapa de normalización

La Tabla 14 recoge las métricas de OCR (que dependen del motor y su
configuración, no del extractor semántico, por lo que se reportan una vez por
configuración de OCR) y el efecto de la normalización. La columna *N* indica el
tamaño de muestra (347 para Tesseract, 100 para EasyOCR; ver nota inicial).

**Tabla 14. Métricas de OCR y de normalización en el test de SROIE.**

| Config. de OCR / normalización | N | CER (página) | WER (página) | CER (regiones) | WER (regiones) | CER del texto normalizado | Δ CER (norm − OCR) | Δ WER (norm − OCR) |
|---|---|---|---|---|---|---|---|---|
| Tesseract `psm 6` — sin normalización | 347 | 0,471 | 0,707 | **0,354** | 0,561 | 0,517 | +0,046 | +0,036 |
| Tesseract `psm 6` — normalización de espacios (`baseline`) | 347 | 0,471 | 0,707 | 0,354 | 0,561 | 0,517 | +0,046 | +0,036 |
| Tesseract `psm 6` — normalización completa | 347 | 0,471 | 0,707 | 0,354 | 0,561 | 0,518 | +0,046 | +0,039 |
| Tesseract `psm 3` — normalización de espacios | 347 | 0,507 | 0,699 | 0,381 | 0,582 | 0,848 | +0,341 | +0,282 |
| EasyOCR — normalización de espacios | 100 | **0,414** | 0,698 | 0,343 | 0,655 | 0,411 | −0,003 | 0,000 |
| EasyOCR — normalización completa (`strong`) | 100 | 0,414 | 0,698 | 0,343 | 0,655 | 0,407 | −0,007 | −0,016 |

*Fuente: elaboración propia a partir de `results/runs/ablation_347/ablation_results.csv` (filas Tesseract) y `results/runs/ablation_100/` (filas EasyOCR).*

Lecturas principales:

- **Ningún motor alcanza el umbral CER < 15 %.** El mejor CER alineado por
  regiones es 0,354 (Tesseract `psm 6`, 347 docs); el mejor CER de página
  completa es 0,414 (EasyOCR, 100 docs). En el subconjunto común de 100
  documentos los dos motores rinden de forma muy parecida (Tesseract `psm 6`:
  CER de página 0,433 / alineado 0,323; EasyOCR: 0,414 / 0,343), así que el
  cambio de motor no acerca el resultado al objetivo. La distancia respecto al
  15 % es grande y se atribuye a tres causas, todas reconocidas: (i) **la
  ingestión no aplica preprocesado de imagen** —binarización adaptativa,
  corrección de inclinación, eliminación de ruido—, identificado en el apartado
  2.2.2 como determinante de la calidad del OCR sobre documentos degradados, y
  SROIE contiene precisamente recibos en papel térmico, arrugados o con
  tipografías estilizadas; (ii) los motores se usan en su **configuración por
  defecto sin ajuste** ni *ensembling*; y (iii) el **protocolo de evaluación es
  más estricto** que el oficial de SROIE Task-1 (que evalúa regiones detectadas
  con emparejamiento por IoU sobre sistemas con detección dedicada, y cuyo
  *leaderboard* —del orden del 94–97 % de F-measure, ≈ 3–6 % de CER— refleja ese
  montaje específico, no una llamada a un motor «de fábrica»).
- **El coste de recursos del motor de OCR es muy distinto.** Tesseract procesó
  los 347 documentos con una huella de memoria inferior a 1 GB y unos pocos
  minutos por configuración; EasyOCR (PyTorch) no llegó a completar los 347 en el
  entorno de ~7,7 GB de RAM (el proceso se agota tras ~150–180 documentos y el
  sistema operativo lo elimina), de ahí que sus cifras se reporten sobre los
  primeros 100. Este contraste es relevante para el criterio de «ejecución local»
  del apartado 3.3.4 y matiza la elección de motor del ADR-002: la mayor
  robustez de EasyOCR frente al ruido (apartado 2.2.1) viene con un coste de
  cómputo que puede ser prohibitivo en hardware modesto.
- **El modo de segmentación de Tesseract importa.** `psm 6` (bloque único,
  adecuado para recibos) es mejor que `psm 3` (segmentación automática
  multibloque) en todas las métricas de OCR (CER alineado 0,354 vs. 0,381), y la
  diferencia se amplifica aguas abajo (apartado 4.3.4): `psm 3` fragmenta la
  página en varios bloques cuyos números de línea se reinician, lo que hace que
  la agrupación de palabras en segmentos —que actualmente se basa solo en el
  identificador de línea— mezcle líneas de bloques distintos; de ahí el CER del
  texto normalizado de 0,848 con `psm 3` (frente a 0,517 con `psm 6`). Es una
  limitación conocida de la etapa de normalización (ver apartado 5.2) y un motivo
  añadido para fijar `psm 6` como configuración de referencia.
- **El efecto de la normalización sobre el CER es nulo o ligeramente negativo.**
  Con Tesseract `psm 6` el CER del texto normalizado es ~0,046 peor que el del
  texto del OCR, porque la reagrupación de palabras en líneas por identificador
  de línea produce un orden de lectura algo distinto al de las regiones del
  ground truth; con EasyOCR la diferencia es despreciable (−0,003 a −0,007). Es
  más: las tres variantes de normalización con Tesseract `psm 6` —ninguna,
  espacios, y espacios + correcciones de artefactos + homogeneización de
  importes— dan exactamente el mismo CER (0,471), el mismo CER normalizado
  (≈0,517) y, como se verá, el mismo F1 semántico. Las correcciones implementadas
  son individualmente demasiado infrecuentes en los recibos de SROIE para mover
  las métricas a nivel de corpus, y la homogeneización de importes no afecta al
  extractor de reglas, que ya acepta el separador decimal coma. El valor real de
  la *etapa* de normalización en este sistema es la segmentación palabra→línea
  que realiza de forma incondicional —necesaria para que los extractores basados
  en anclas funcionen—, no las transformaciones activables; un normalizador con
  un repertorio de corrección más amplio (corrección ortográfica, expansión de
  abreviaturas) queda como línea futura.

#### 4.3.4. Resultados del análisis semántico y estudio de ablación

La Tabla 15 recoge la precisión, cobertura y F1 por campo y la media (`macro_f1`)
de cada configuración. (Las tres variantes de normalización con Tesseract `psm 6`
dan idéntico resultado, por lo que se reportan en una sola fila.) La columna *N*
indica el tamaño de muestra.

**Tabla 15. Métricas de análisis semántico por configuración (test de SROIE; F1 por campo y macro-F1).**

| Configuración | N | empresa | dirección | fecha | total | **macro-F1** |
|---|---|---|---|---|---|---|
| Tesseract `psm 6` + reglas (`baseline`; idéntico con/sin normalización) | 347 | 0,366 | 0,256 | 0,772 | 0,618 | **0,503** |
| Tesseract `psm 6` + spaCy NER | 347 | 0,064 | 0,000 | 0,769 | 0,350 | 0,296 |
| Tesseract `psm 6` + Transformers NER | 347 | 0,030 | 0,003 | 0,769 | 0,599 | 0,350 |
| Tesseract `psm 3` + reglas | 347 | 0,018 | 0,000 | 0,759 | 0,466 | 0,310 |
| EasyOCR + reglas (`easyocr_baseline`) | 100 | 0,550 | 0,320 | 0,910 | 0,307 | 0,522 |
| EasyOCR + normalización completa + reglas (`strong`) | 100 | 0,550 | 0,320 | 0,910 | 0,305 | 0,521 |
| EasyOCR + spaCy NER | 100 | 0,087 | 0,000 | 0,889 | 0,368 | 0,336 |
| EasyOCR + Transformers NER | 100 | 0,021 | 0,023 | 0,899 | 0,307 | 0,312 |
| *(referencia)* Tesseract `psm 6` + reglas, sobre los mismos 100 docs | 100 | 0,442 | 0,313 | 0,836 | 0,562 | 0,538 |

*Fuente: elaboración propia a partir de `results/runs/ablation_347/` (filas N = 347) y `results/runs/ablation_100/` (filas N = 100; la última fila repite `baseline` sobre el subconjunto de 100 para comparar el motor de OCR a igualdad de muestra). Comparación por campo: empresa y dirección con `fuzzy_match` (tolerancia 0,15 y 0,20); fecha con `date_match`; total con `numeric_match`.*

Estudio de ablación —contribución de cada componente. Para los factores cuyo
extremo es una configuración de Tesseract, la comparación se hace sobre los 347
documentos partiendo de `baseline` (`macro_f1` = 0,503); para el factor «motor de
OCR» se usa el subconjunto común de 100 documentos.

- **Extractor semántico** (Tesseract `psm 6`, 347 docs). Es el factor más
  determinante. Sustituir el extractor de reglas por spaCy NER hace caer el
  `macro_f1` de 0,503 a 0,296 (Δ −0,21) y por Transformers NER a 0,350 (Δ −0,15).
  El desplome se concentra en `empresa` (0,37 → 0,06 con spaCy, → 0,03 con
  Transformers) y `dirección` (0,26 → 0,00 con spaCy, → 0,003 con Transformers):
  los modelos NER de propósito general —`en_core_web_sm`, entrenado sobre texto
  general; `dslim/bert-base-NER`, sobre noticias— no transfieren a la cabecera de
  un ticket OCR, donde la razón social y la dirección no se parecen a las
  entidades `ORG`/`GPE`/`LOC` de sus corpus de entrenamiento. Sí mantienen el
  rendimiento en `fecha` (≈0,77, gracias al patrón numérico de respaldo) y, el de
  Transformers, en `total` (0,60, casi idéntico al de reglas porque comparte la
  heurística determinista). Conclusión: para los campos de SROIE, sobre texto OCR
  y sin ajuste fino, un extractor de reglas ajustado al dominio supera con
  claridad a un NER preentrenado genérico —resultado coherente con la literatura
  (Chiticariu et al., 2013; Xu et al., 2024) y que motiva el ajuste fino de un
  modelo *layout-aware* como línea futura.
- **Motor de OCR** (extractor de reglas, 100 docs comunes). A igualdad de muestra,
  Tesseract `psm 6` (`macro_f1` 0,538) y EasyOCR (0,522) rinden de forma parecida
  (Δ −0,016), pero redistribuyen el rendimiento por campo: EasyOCR mejora
  `empresa` (0,44 → 0,55) y `fecha` (0,84 → 0,91) —mejor reconocimiento de la
  cabecera— pero empeora mucho `total` (0,56 → 0,31), porque la reconstrucción de
  líneas por agrupación vertical de centros desordena con frecuencia la zona
  inferior del recibo, donde aparece la línea «TOTAL: …». `dirección` apenas
  varía (0,31 → 0,32): ningún motor lo extrae bien. (Sobre los 347, Tesseract
  `psm 6` + reglas obtiene 0,503; no hay cifra de EasyOCR a 347 por la limitación
  de memoria descrita en 4.3.3.)
- **Normalización** (Tesseract `psm 6` + reglas, 347 docs). Efecto **nulo**: las
  tres variantes (ninguna / espacios / completa) dan `macro_f1` = 0,503 y los
  mismos F1 por campo. Como se explicó en 4.3.3, las correcciones son demasiado
  infrecuentes y no tocan las anclas del extractor de reglas.
- **Modo de segmentación de Tesseract** (extractor de reglas, 347 docs). Pasar de
  `psm 6` a `psm 3` hunde el `macro_f1` de 0,503 a 0,310 (Δ −0,19): `empresa` cae
  a 0,02 y `dirección` a 0,00, porque la fragmentación multibloque rompe la
  segmentación por líneas y deja sin anclas válidas al extractor (`fecha` y
  `total`, que no dependen de la estructura de cabecera, se mantienen). Es la
  evidencia más clara de que la configuración de una etapa «sencilla» puede
  determinar el rendimiento global, lo que justifica exponerla como punto de
  ablación.
- **Mejor configuración.** Sobre el *split* completo (347), el máximo `macro_f1`
  (0,503) lo obtiene la configuración de referencia `baseline` (Tesseract `psm 6`
  + normalización de espacios + extractor de reglas). Sobre el subconjunto de 100,
  `baseline` también es la mejor (0,538), por delante de `easyocr_baseline` (0,522)
  y de `strong` (0,521; este último queda ligeramente por debajo por la regresión
  en `total`). Es decir, en este sistema y sobre SROIE, la combinación más simple
  es también la mejor; las piezas más sofisticadas (NER preentrenado, OCR
  profundo) no aportan netamente sin ajuste al dominio.

#### 4.3.5. Síntesis de la evaluación

De los dos umbrales cuantitativos del apartado 3.2, **no se alcanza ninguno con
las configuraciones evaluadas «de fábrica»**: el mejor CER alineado por regiones
es 0,354 sobre el *split* completo (0,323 sobre los 100 documentos), frente al
objetivo < 0,15; y el mejor `macro_f1` es 0,503 sobre los 347 (0,538 sobre los
100), frente al objetivo > 0,75. El único campo que alcanza el umbral por F1 es
`fecha` —y por poco: 0,77 con Tesseract `psm 6` + reglas sobre los 347, 0,91 con
EasyOCR sobre los 100—. El sistema cumple plenamente, en cambio, el resto de la
métrica de éxito del OE3 (Tabla 4): evaluación granular por etapa y *deltas
cuantificados por módulo* (sección 4.3.4). La interpretación de este resultado y
su encaje con el grado de consecución del objetivo general se desarrollan en el
apartado 5.1.

---

## 5. Conclusiones y trabajo futuro

### 5.1. Conclusiones

El trabajo abordó el problema de la explotación automática de documentación no
estructurada mediante el diseño, implementación y evaluación de una arquitectura
software modular. Las conclusiones se articulan en torno a los cuatro objetivos
específicos.

**OE1 (diseño).** Se diseñó y especificó una arquitectura modular de cuatro
etapas con interfaces JSON versionadas, fundamentada en tres principios
canónicos de ingeniería del software —ocultación de información (Parnas, 1972),
*pipes and filters* (Hohpe y Woolf, 2003) y mitigación de la deuda técnica en
ML (Sculley et al., 2015)—, cada uno materializado en un punto concreto del
código (Tabla 12). El diseño se documentó mediante el documento de arquitectura,
los esquemas JSON y los registros de decisión arquitectónica (ADR). *Objetivo
alcanzado.*

**OE2 (implementación).** Se implementó el pipeline en Python con dos motores de
OCR intercambiables (Tesseract, EasyOCR), un normalizador por reglas con
transformaciones activables individualmente y tres extractores semánticos
intercambiables (reglas, spaCy NER, Hugging Face Transformers NER), todos
seleccionables por YAML sin tocar código; con persistencia de intermedios,
provenance en metadatos, control de versiones con Git y una suite de pruebas con
cobertura ≥ 70 % en los módulos críticos y pipeline ejecutable extremo a extremo.
*Objetivo alcanzado.*

**OE3 (evaluación).** Se evaluó el sistema sobre el *split* de test de SROIE de
forma granular por etapa —CER/WER (página completa y alineado por regiones) en
OCR; Δ CER/WER en normalización; precisión/cobertura/F1 por campo y agregado en
análisis semántico— y se ejecutó un estudio de ablación que cuantifica el
impacto de cada componente (Tablas 14–15). En cuanto a los umbrales del apartado
3.2: el mejor `macro_f1` obtenido es **0,503** sobre el *split* de test completo
(347 docs, configuración `baseline`; **0,538** sobre el subconjunto de 100),
inferior al objetivo > 0,75 —el único campo que alcanza el umbral es `fecha`, con
F1 ≈ 0,77 sobre los 347 y hasta 0,91 con EasyOCR sobre los 100—; y el mejor CER
alineado por regiones es **0,354** sobre los 347 (Tesseract `psm 6`; 0,323 sobre
los 100), muy por encima del objetivo < 0,15. *Objetivo alcanzado en cuanto a la
evaluación granular por etapa y al estudio de ablación con deltas por módulo; los
dos umbrales cuantitativos no se alcanzan con las configuraciones «de fábrica»
evaluadas y se analizan como limitación en el OE4.*

**OE4 (análisis crítico).** Las principales limitaciones identificadas son:
(i) *de OCR*: la ingestión no aplica preprocesado de imagen (binarización,
deskew, eliminación de ruido), reconocido en la literatura (apartado 2.2.2) como
determinante de la calidad del OCR sobre documentos degradados; el CER obtenido
con motores «de fábrica» y un protocolo de página completa/regiones queda por
encima del umbral aspiracional del 15 %, que reflejaba las cifras del
leaderboard de SROIE Task-1 —obtenidas con sistemas de detección y preprocesado
dedicados y un protocolo de emparejamiento por IoU—; (ii) *de generalización*:
SROIE son tickets en inglés, por lo que las conclusiones no se trasladan
directamente a documentos en español ni a otros tipos documentales (riesgo de
validez externa ya anticipado en el apartado 3.3.7); además, el extractor de
reglas está ajustado a las regularidades de SROIE (firmas de razón social
malayas, encabezados de cliente, exclusiones de subtotal/IVA), lo que limita su
transferibilidad; (iii) *metodológicas*: los extractores NER se usan
preentrenados sin ajuste fino, lo que penaliza especialmente a empresa y
dirección; y la confianza de los campos extraídos es por ahora heurística (no
deriva de la confianza del OCR), y `source_segments` no se rellena, de modo que
la trazabilidad campo→segmento prevista en el contrato es parcial; (iv) *de
recursos / reproducibilidad*: EasyOCR (PyTorch) no pudo ejecutarse sobre el
*split* de test completo en el entorno disponible (~7,7 GB de RAM) por
agotamiento de memoria, por lo que sus cuatro configuraciones se reportan sobre
los primeros 100 documentos en lugar de los 347; las comparaciones que implican
al motor de OCR se hacen, por tanto, a igualdad de muestra sobre ese subconjunto.

Sobre la pregunta de investigación —cómo debe diseñarse una arquitectura
software modular que permita evaluar de forma granular cada etapa y alcanzar
umbrales útiles en la práctica—, el trabajo muestra que (a) la descomposición en
módulos con contratos JSON versionados *sí* permite la evaluación aislada por
etapa y el estudio de ablación, hasta el punto de poder atribuir cada error a una
etapa concreta y cuantificar la contribución de cada componente —el estudio de
ablación revela, por ejemplo, que el extractor semántico es el factor dominante
(ΔF1 ≈ −0,21 al sustituir el extractor de reglas por un NER preentrenado
genérico), que el modo de segmentación del OCR es crítico para los campos de
cabecera (ΔF1 ≈ −0,19 de `psm 6` a `psm 3`), y que la normalización por reglas
tiene efecto nulo sobre las métricas de SROIE—; y (b) los umbrales cuantitativos
del apartado 3.2 **no se alcanzan** con componentes «de fábrica» (CER alineado
≈ 0,35 sobre los 347 y ≈ 0,32 sobre los 100, frente a < 0,15; `macro_f1` ≈ 0,50
sobre los 347 y ≈ 0,54 sobre los 100, frente a > 0,75, salvo el campo `fecha`),
siendo el preprocesado de imagen en la ingestión y el ajuste fino de un modelo
*layout-aware* en el análisis semántico las dos palancas con mayor margen de
mejora, en coherencia con lo revisado en el Capítulo 2. Esta brecha no
invalida la contribución arquitectónica: precisamente porque el sistema es
modular y evaluable por etapas, ha sido posible *localizar* dónde está el margen
de mejora, que es lo que un sistema monolítico o end-to-end no permitiría.

*Respuesta a la observación del director (¿por qué una herramienta propia si el
estado del arte ofrece múltiples herramientas?):* el objetivo del trabajo no es
mejorar un componente concreto de OCR o de PLN —para eso ya existen herramientas
maduras, que de hecho se integran como módulos (Tesseract, EasyOCR, spaCy,
Transformers)— sino demostrar que es viable y valioso *integrarlas* en una
arquitectura modular, evaluable y reproducible. La ventaja esperada —y
constatada— es triple: (1) evaluación granular, que permite saber dónde está el
error (algo imposible en un sistema monolítico o end-to-end); (2)
sustituibilidad, que permite incorporar componentes nuevos —incluido un modelo
end-to-end como módulo interno— con una sola alta en el registro; y (3)
reproducibilidad y trazabilidad, vía contratos versionados y provenance. Las
plataformas open-source recientes (Docling, Marker; apartado 2.2.4) validan, a
mayor escala, exactamente esta filosofía.

### 5.2. Líneas de trabajo futuro

Priorizadas por impacto esperado sobre el rendimiento del pipeline:

1. **Preprocesado de imagen en la etapa de ingestión** *(impacto esperado:
   alto sobre CER/WER)*. Implementar un `ImageIngester` con binarización
   adaptativa (Sauvola y Pietikäinen, 2000), corrección de inclinación y
   eliminación de ruido, registrando las operaciones en `preprocessing_applied`.
   Es la palanca con mayor margen para acercar el CER al umbral del 15 % y, por
   propagación, para mejorar la extracción semántica; además es un punto de
   ablación natural (con/sin preprocesado).

2. **Ajuste fino de un modelo *layout-aware* para el análisis semántico**
   *(impacto esperado: alto sobre F1 de empresa y dirección)*. Sustituir o
   complementar los extractores NER de propósito general por un modelo tipo
   LayoutLMv3 (Huang et al., 2022) ajustado sobre el *split* de entrenamiento de
   SROIE, que aprovecha la disposición espacial del texto —la información que más
   distingue empresa, dirección, fecha y total en un ticket—. Cuantificaría
   cuánto del *gap* frente al extractor de reglas se debe al dominio y cuánto a
   la falta de ajuste.

3. **Extractor generativo basado en LLM/VLM** *(impacto esperado: medio-alto;
   contrapartidas de coste y privacidad)*. Implementar el hueco `LlmExtractor` en
   régimen *zero-shot*/*few-shot* (con *structured output*), como cota superior
   de referencia frente a los enfoques discriminativos, y opcionalmente un VLM
   como motor de OCR dentro de la etapa correspondiente. La arquitectura modular
   admite ambos sin cambios estructurales.

4. **Completar la trazabilidad y la confianza** *(impacto esperado: medio sobre
   la utilidad práctica, no sobre las métricas)*. Hacer que los extractores
   deriven la `confidence` de cada campo de la confianza media del OCR de sus
   segmentos fuente y rellenen `source_segments`, cerrando la trazabilidad
   campo→segmento prevista en el contrato.

5. **Extensión a PDF y a documentos en español** *(impacto esperado: amplía el
   alcance)*. Implementar `PdfIngester` (renderizado de páginas + detección de
   capa de texto para enrutar el salto de OCR) y validar el pipeline sobre una
   muestra de documentos administrativos en español, sustituyendo los componentes
   lingüísticos (modelo spaCy/Transformers en español), tal como anticipa el
   apartado de alcance del Capítulo 1.

6. **Armonización del protocolo de evaluación con SROIE Task-1** *(impacto
   esperado: comparabilidad)*. Incorporar el emparejamiento por IoU sobre
   regiones detectadas para reportar cifras directamente comparables con el
   leaderboard, además del CER alineado por regiones ya implementado.

7. **Evaluación a escala completa de los motores pesados** *(impacto esperado:
   robustez de las conclusiones)*. Añadir al evaluador la posibilidad de procesar
   el *split* por lotes con reinicio del proceso entre lotes (y/o liberar
   explícitamente el modelo de PyTorch entre configuraciones) para que EasyOCR
   —y, en el futuro, modelos aún más pesados— puedan evaluarse sobre los 347
   documentos en hardware con memoria limitada; alternativamente, ejecutar esos
   motores en una máquina con GPU. Mientras tanto, las cuatro configuraciones con
   EasyOCR de este trabajo se reportan sobre los primeros 100 documentos
   (apartado 4.3.3).
