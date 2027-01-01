/**
 * Pure deterministic helper to generate dataset-aware suggested questions
 * for InsightForge's AI Analyst using metadata already returned by POST /inspect.
 *
 * Uses zero network or LLM calls and suggests only operations/charts supported
 * by the backend tools: get_dataset_summary, get_column_info, filter_data,
 * aggregate_data, correlation_analysis, and visualize_data (bar, line,
 * histogram, scatter).
 */

const MAX_SUGGESTIONS = 4
const MAX_GROUP_CARDINALITY = 20

const DEFAULT_SUGGESTIONS = [
  'Give me a summary of this dataset',
  'Show column types and missing values',
  'Calculate correlations between numerical columns',
  'Plot a histogram of a numerical column',
]

const IDENTIFIER_TOKEN_PATTERN =
  /(?:^|[\s_-])(?:id|identifier|uuid|guid|pk|fk|ssn|ein|tin|zip|zipcode|postal|postcode|phone|phonenumber|mobile|fax|tel|email)(?:$|[\s_-])/i

const IDENTIFIER_COMPOUND_PATTERN =
  /(?:zip\s*code|postal\s*code|phone\s*number|serial\s*number|account\s*number|tracking\s*number)/i

const CAMEL_IDENTIFIER_PATTERN = /(?:[a-z0-9]Id|[a-z]ID|_id|-id)$/

const NUMERIC_DTYPE_PATTERN = /^(?:int|uint|float|double|decimal|number)/i
const DATE_DTYPE_PATTERN = /^(?:date|time|timestamp)/i
const DATE_NAME_PATTERN = /(?:^|[\s_-])(?:date|time|timestamp|year|month|day|created|updated)(?:$|[\s_-])/i

const MEAN_METRIC_PATTERN =
  /(?:score|grade|gpa|rate|ratio|avg|average|mean|age|percent|pct|rating|price|discount|temperature|temp|latency|duration|bmi|height|weight)/i

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function normalizeColumnList(rawColumns) {
  if (!Array.isArray(rawColumns)) return []
  const seen = new Set()
  const result = []
  for (const col of rawColumns) {
    if (typeof col !== 'string') continue
    const trimmed = col.trim()
    if (!trimmed || seen.has(trimmed)) continue
    seen.add(trimmed)
    result.push(trimmed)
  }
  return result
}

function isIdentifierColumn(columnName, missingIntelColumns) {
  const intel = missingIntelColumns?.[columnName]
  if (isPlainObject(intel) && intel.is_identifier === true) {
    return true
  }
  const name = String(columnName).trim()
  return (
    IDENTIFIER_TOKEN_PATTERN.test(name) ||
    IDENTIFIER_COMPOUND_PATTERN.test(name) ||
    CAMEL_IDENTIFIER_PATTERN.test(name)
  )
}

function isNumericDtype(dtype) {
  return typeof dtype === 'string' && NUMERIC_DTYPE_PATTERN.test(dtype.trim())
}

function isDateColumn(columnName, dtype) {
  if (typeof dtype === 'string' && DATE_DTYPE_PATTERN.test(dtype.trim())) {
    return true
  }
  return DATE_NAME_PATTERN.test(String(columnName))
}

function pickAggregation(columnName) {
  if (MEAN_METRIC_PATTERN.test(String(columnName))) {
    return { op: 'mean', label: 'average' }
  }
  return { op: 'sum', label: 'total' }
}

function getTotalMissing(dataset, report) {
  if (typeof dataset?.missingValues === 'number' && Number.isFinite(dataset.missingValues)) {
    return dataset.missingValues
  }
  if (isPlainObject(report?.missing_values)) {
    return Object.values(report.missing_values).reduce(
      (sum, count) => sum + (Number.isFinite(Number(count)) ? Number(count) : 0),
      0
    )
  }
  return 0
}

function pickStrongestCorrelationPair(correlationMatrix, candidateColumns) {
  if (!isPlainObject(correlationMatrix) || candidateColumns.length < 2) {
    return null
  }

  const candidateSet = new Set(candidateColumns)
  let bestPair = null
  let bestAbs = -1

  for (const colA of Object.keys(correlationMatrix)) {
    if (!candidateSet.has(colA)) continue
    const row = correlationMatrix[colA]
    if (!isPlainObject(row)) continue

    for (const colB of Object.keys(row)) {
      if (colB === colA || !candidateSet.has(colB)) continue
      const val = Number(row[colB])
      if (!Number.isFinite(val)) continue
      const absVal = Math.abs(val)
      if (absVal > bestAbs) {
        bestAbs = absVal
        bestPair = [colA, colB]
      }
    }
  }

  return bestPair
}

function addUnique(list, question) {
  if (list.length >= MAX_SUGGESTIONS) return
  if (typeof question !== 'string' || !question.trim()) return
  if (!list.includes(question)) {
    list.push(question)
  }
}

/**
 * Generate up to 4 dataset-aware suggested questions from uploaded dataset metadata.
 *
 * @param {object|null|undefined} dataset - Dataset state object produced by UploadZone.
 * @returns {string[]} Array of 1 to 4 suggested natural-language questions.
 */
export function generateSuggestedQuestions(dataset) {
  if (!isPlainObject(dataset)) {
    return [...DEFAULT_SUGGESTIONS]
  }

  const report = isPlainObject(dataset.backendReport) ? dataset.backendReport : null
  const missingIntelColumns = isPlainObject(report?.missing_value_intelligence?.columns)
    ? report.missing_value_intelligence.columns
    : {}
  const dataTypes = isPlainObject(report?.data_types)
    ? report.data_types
    : isPlainObject(dataset.dataTypes)
      ? dataset.dataTypes
      : {}
  const numericalAnalysis = isPlainObject(report?.numerical_analysis)
    ? report.numerical_analysis
    : {}
  const categoricalAnalysis = isPlainObject(report?.categorical_analysis)
    ? report.categorical_analysis
    : {}

  const allColumns = normalizeColumnList(
    Array.isArray(report?.column_names) && report.column_names.length > 0
      ? report.column_names
      : Array.isArray(dataset.columnNames) && dataset.columnNames.length > 0
        ? dataset.columnNames
        : Object.keys(dataTypes).length > 0
          ? Object.keys(dataTypes)
          : dataset.headers
  )

  if (allColumns.length === 0) {
    return [...DEFAULT_SUGGESTIONS]
  }

  const totalRows = Number.isFinite(Number(report?.rows))
    ? Number(report.rows)
    : Number.isFinite(Number(dataset.totalRows))
      ? Number(dataset.totalRows)
      : 0

  const totalMissing = getTotalMissing(dataset, report)

  // 1. Identify numerical columns (excluding identifier-like columns and empty columns)
  const rawNumericColumns = allColumns.filter((col) => {
    const numStats = numericalAnalysis[col]
    if (isPlainObject(numStats)) {
      if (typeof numStats.count === 'number' && numStats.count === 0) return false
      return true
    }
    if (isPlainObject(missingIntelColumns[col]) && typeof missingIntelColumns[col].is_numeric === 'boolean') {
      return missingIntelColumns[col].is_numeric
    }
    return isNumericDtype(dataTypes[col])
  })

  const numericColumns = rawNumericColumns.filter(
    (col) => !isIdentifierColumn(col, missingIntelColumns)
  )

  // Prefer non-constant numerical columns when statistics are available
  const variableNumericColumns = numericColumns.filter((col) => {
    const std = numericalAnalysis[col]?.std
    return !(typeof std === 'number' && std === 0)
  })
  const usableNumeric =
    variableNumericColumns.length > 0 ? variableNumericColumns : numericColumns

  // 2. Identify low/moderate-cardinality categorical columns (excluding identifiers & dates)
  const numericSet = new Set(rawNumericColumns)
  const hasCategoricalStats = Object.keys(categoricalAnalysis).length > 0

  const categoricalCandidates = allColumns.filter((col) => {
    if (numericSet.has(col)) return false
    if (isIdentifierColumn(col, missingIntelColumns)) return false
    if (isDateColumn(col, dataTypes[col])) return false

    if (hasCategoricalStats && isPlainObject(categoricalAnalysis[col])) {
      const uniqueCount = Number(categoricalAnalysis[col].unique_values)
      if (!Number.isFinite(uniqueCount) || uniqueCount < 2) return false
      if (uniqueCount > MAX_GROUP_CARDINALITY) return false
      if (totalRows > 0 && totalRows <= 40 && uniqueCount >= totalRows) return false
      return true
    }

    if (hasCategoricalStats) {
      return false
    }

    // Fallback when only columnNames + dataTypes are available
    const dtype = dataTypes[col]
    if (typeof dtype === 'string') {
      return !isNumericDtype(dtype) && !DATE_DTYPE_PATTERN.test(dtype.trim())
    }
    return false
  })

  const categoricalColumns = [...categoricalCandidates].sort((a, b) => {
    const ua = Number(categoricalAnalysis[a]?.unique_values)
    const ub = Number(categoricalAnalysis[b]?.unique_values)
    if (!Number.isFinite(ua) || !Number.isFinite(ub)) return 0
    // Prefer compact grouping categories (2–12 unique values) over larger ones (13–20)
    const aTier = ua <= 12 ? 0 : 1
    const bTier = ub <= 12 ? 0 : 1
    if (aTier !== bTier) return aTier - bTier
    return ua - ub
  })

  const corrPair = pickStrongestCorrelationPair(
    report?.correlation_analysis,
    usableNumeric
  )

  const num1 = usableNumeric[0] || null
  const num2 = usableNumeric[1] || null
  const cat1 = categoricalColumns[0] || null
  const questions = []

  // Case A: Both categorical and numerical columns are available
  if (cat1 && num1) {
    const agg = pickAggregation(num1)
    addUnique(questions, `Plot a bar chart of ${num1} by ${cat1}`)

    if (corrPair) {
      addUnique(questions, `Plot a scatter chart of ${corrPair[0]} vs ${corrPair[1]}`)
    } else if (num2) {
      addUnique(questions, `Plot a scatter chart of ${num1} vs ${num2}`)
    }

    addUnique(questions, `Which ${cat1} has the highest ${agg.label} ${num1}?`)

    // Pick a distinct numeric column for the histogram if available
    const histCol =
      (corrPair && corrPair[1] !== num1 ? corrPair[1] : null) ||
      num2 ||
      num1
    if (totalMissing > 0 && questions.length < MAX_SUGGESTIONS) {
      addUnique(questions, 'Show column types and missing values')
    } else {
      addUnique(questions, `Plot a histogram of ${histCol}`)
    }

    if (questions.length < MAX_SUGGESTIONS) {
      addUnique(questions, `Plot a histogram of ${histCol}`)
    }
    if (questions.length < MAX_SUGGESTIONS) {
      addUnique(questions, 'Give me a summary of this dataset')
    }
    return questions
  }

  // Case B: Numerical columns only (no suitable grouping category)
  if (num1) {
    const agg = pickAggregation(num1)
    if (corrPair) {
      addUnique(questions, `Plot a scatter chart of ${corrPair[0]} vs ${corrPair[1]}`)
      addUnique(questions, 'Calculate correlations between numerical columns')
    } else if (num2) {
      addUnique(questions, `Plot a scatter chart of ${num1} vs ${num2}`)
      addUnique(questions, 'Calculate correlations between numerical columns')
    }
    addUnique(questions, `Plot a histogram of ${num1}`)
    addUnique(questions, `What is the ${agg.label} ${num1} in this dataset?`)
    if (totalMissing > 0) {
      addUnique(questions, 'Show column types and missing values')
    }
    addUnique(questions, 'Give me a summary of this dataset')
    addUnique(questions, 'Show column types and missing values')
    return questions
  }

  // Case C: Categorical columns only (no usable non-identifier numerical columns)
  if (cat1) {
    addUnique(questions, `Which ${cat1} has the highest count?`)
    const mostFrequent = categoricalAnalysis[cat1]?.most_frequent
    if (
      typeof mostFrequent === 'string' &&
      mostFrequent.trim() &&
      mostFrequent.trim().length <= 40
    ) {
      addUnique(
        questions,
        `Filter rows where ${cat1} equals "${mostFrequent.trim()}"`
      )
    }
    addUnique(questions, 'Show column types and missing values')
    addUnique(questions, 'Give me a summary of this dataset')
    return questions
  }

  // Case D: Only identifier/date columns or incomplete metadata
  addUnique(questions, 'Give me a summary of this dataset')
  addUnique(questions, 'Show column types and missing values')
  return questions
}
