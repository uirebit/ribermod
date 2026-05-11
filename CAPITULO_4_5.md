# Capítulos 4 y 5 — borrador para la memoria del TFM

> **Nota de uso.** Este fichero contiene el texto propuesto para los apartados
> 4.1, 4.2 y 4.3 (Capítulo 4, *Desarrollo específico de la contribución*) y 5.1
> y 5.2 (Capítulo 5, *Conclusiones y trabajo futuro*), redactado para encajar
> con los capítulos 1–3 ya validados. Las tablas están en Markdown; al pasarlas
> al `.docx` conviene aplicar el estilo de tabla y los pies de tabla habituales
> de UNIR. La numeración de figuras continúa en *Figura 3* y la de tablas en
> *Tabla 8* (el documento actual llega hasta *Figura 2* y *Tabla 7*).
>
> Los números de la evaluación (apartado 4.3) provienen de la ejecución del
> estudio de ablación sobre los primeros 100 documentos del *split* de test de
> SROIE (`scripts/run_ablation_study.py`, salida en
> `results/runs/ablation_100/`). Si finalmente se ejecuta sobre el *split*
> completo (347 documentos) basta con regenerar las tablas a partir del nuevo
> `ablation_results.csv`.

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
SROIE (`rth/sroie-2019-v2`, 347 documentos; las cifras de esta sección
corresponden a los primeros **100** documentos de ese *split* — `LIMIT`
configurable, regenerables sobre los 347 reejecutando el estudio). Cada
documento se procesa con `scripts/run_ablation_study.py`, que para cada
configuración recorre los documentos, persiste todos los intermedios y compara
contra el ground truth del dataset:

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

**Tabla 13. Configuraciones del estudio de ablación.**

| Configuración | OCR | Normalización | Análisis semántico | Factor que aísla |
|---------------|-----|---------------|--------------------|------------------|
| `baseline` | Tesseract `psm 6` | espacios | reglas | referencia |
| `easyocr_baseline` | EasyOCR | espacios | reglas | motor de OCR |
| `tesseract_spacy` | Tesseract `psm 6` | espacios | spaCy NER | extractor (reglas → spaCy) |
| `tesseract_transformers` | Tesseract `psm 6` | espacios | Transformers NER | extractor (reglas → Transformers) |
| `easyocr_spacy` | EasyOCR | espacios | spaCy NER | OCR × extractor |
| `easyocr_transformers` | EasyOCR | espacios | Transformers NER | OCR × extractor |
| `ablation/no_normalization` | Tesseract `psm 6` | ninguna | reglas | normalización (vs. ninguna) |
| `ablation/normalization_full` | Tesseract `psm 6` | espacios + artefactos + moneda | reglas | normalización (vs. completa) |
| `ablation/tesseract_psm3` | Tesseract `psm 3` | espacios | reglas | modo de segmentación de Tesseract |
| `strong` | EasyOCR | espacios + artefactos + moneda | reglas | mejor combinación |

#### 4.3.2. Resultados de ingestión

<<PENDIENTE — rellenar con los datos del estudio: tasa de éxito de ingestión por
configuración (se espera ≈ 100 %, ya que `ImageIngester` solo lee la imagen y
registra sus dimensiones); comentar los documentos que fallen, si los hay.>>

#### 4.3.3. Resultados de OCR y de la etapa de normalización

<<PENDIENTE — Tabla 14: por configuración, CER y WER de página completa, CER y
WER alineados por regiones, y CER del texto normalizado con su Δ respecto al CER
del OCR. Comparar Tesseract `psm 6` vs. `psm 3` vs. EasyOCR. Discutir si se
alcanza el umbral CER < 15 % (apartado 3.2) y, en caso contrario, atribuir la
diferencia a (i) la ausencia de preprocesado de imagen en la ingestión —
binarización, corrección de inclinación, eliminación de ruido—, mencionado como
relevante en el apartado 2.2.2, (ii) el uso de la configuración de motor por
defecto sin ajuste, y (iii) la diferencia de protocolo respecto a SROIE
Task-1.>>

<<PENDIENTE — comentar el efecto de la normalización: la Δ de CER es pequeña (la
normalización por reglas apenas altera el CER frente al ground truth de
regiones; incluso puede aumentarlo ligeramente porque la reagrupación de
palabras en líneas por identificador de línea diverge del orden de las regiones
del ground truth), pero su valor real es aguas abajo —produce un texto
estructurado por líneas que los extractores basados en anclas necesitan—, lo
que se evidencia mejor en la comparación de F1 semántico entre
`no_normalization`, `baseline` y `normalization_full` (apartado 4.3.4).>>

#### 4.3.4. Resultados del análisis semántico y estudio de ablación

<<PENDIENTE — Tabla 15: por configuración, P/R/F1 por campo (empresa, dirección,
fecha, total) y `macro_f1`. Lectura recomendada:
- Comparar `baseline` vs. `easyocr_baseline` para el efecto del motor de OCR
  sobre la extracción.
- Comparar `baseline` vs. `tesseract_spacy` vs. `tesseract_transformers` para
  el efecto del extractor (reglas vs. NER de propósito general).
- Comparar `no_normalization` vs. `baseline` vs. `normalization_full` para el
  efecto de la normalización.
- Comparar `baseline` vs. `ablation/tesseract_psm3` para el efecto del modo de
  segmentación.
- Señalar la mejor configuración (`strong` o la que resulte) y discutir si
  alcanza F1 > 0,75 (apartado 3.2): probablemente se alcanza en `total` y
  `fecha` y queda por debajo en `empresa` y, sobre todo, `dirección`, que es el
  campo más sensible al ruido del OCR y a las divergencias de formato; comentar
  el `macro_f1` resultante.
- Cuantificar las Δ por módulo (ΔF1 al cambiar de motor de OCR, al añadir
  normalización, al cambiar de extractor) — esto cubre el «deltas cuantificados
  por módulo» de la métrica de éxito del OE3 (Tabla 4).>>

#### 4.3.5. Síntesis de la evaluación

<<PENDIENTE — párrafo de cierre del apartado: recoger en una frase si se cumplen
los umbrales del apartado 3.2 (CER < 15 % de OCR, F1 > 0,75 de análisis
semántico) y, en su caso, remitir al apartado 5.1 para la discusión del grado de
consecución del objetivo general.>>

---

## 5. Conclusiones y trabajo futuro

### 5.1. Conclusiones

<<ESQUELETO — desarrollar con los números finales del apartado 4.3.>>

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
impacto de cada componente (Tablas 14–15). <<Indicar aquí si se cumplen los
umbrales: el F1 <<de la mejor configuración / agregado>> es <<valor>>; el CER
alineado por regiones del mejor motor es <<valor>>, <<por encima/por debajo>>
del umbral del 15 % — ver discusión abajo.>> *Objetivo alcanzado en cuanto a la
evaluación granular y la ablación; el umbral de CER se discute como limitación.*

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
la trazabilidad campo→segmento prevista en el contrato es parcial.

Sobre la pregunta de investigación —cómo debe diseñarse una arquitectura
software modular que permita evaluar de forma granular cada etapa y alcanzar
umbrales útiles en la práctica—, el trabajo muestra que (a) la descomposición en
módulos con contratos JSON versionados *sí* permite la evaluación aislada por
etapa y el estudio de ablación, hasta el punto de poder atribuir cada error a
una etapa concreta y cuantificar la contribución de cada componente; y (b) los
umbrales se alcanzan parcialmente —<<resumir>>—, siendo el preprocesado de
imagen y el ajuste fino del análisis semántico las dos palancas con mayor margen
de mejora, en coherencia con lo revisado en el Capítulo 2.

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
