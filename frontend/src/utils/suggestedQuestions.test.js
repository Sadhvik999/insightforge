import test from 'node:test'
import assert from 'node:assert/strict'
import { generateSuggestedQuestions } from './suggestedQuestions.js'

function assertNoUnsupportedOperations(questions) {
  const unsupportedPattern = /\b(iqr|outlier|outliers|pie chart|box plot|boxplot|heatmap|violin|forecast|predict|regression)\b/i
  for (const q of questions) {
    assert.equal(
      unsupportedPattern.test(q),
      false,
      `Question contains unsupported operation/chart type: "${q}"`
    )
  }
}

function assertOnlyExistingColumns(questions, allowedColumns, datasetSpecificBanned = []) {
  for (const banned of datasetSpecificBanned) {
    for (const q of questions) {
      assert.equal(
        q.toLowerCase().includes(banned.toLowerCase()),
        false,
        `Question unexpectedly mentions excluded column "${banned}": "${q}"`
      )
    }
  }
  assert.ok(questions.length >= 1 && questions.length <= 4)
  for (const q of questions) {
    assert.equal(typeof q, 'string')
    assert.ok(q.trim().length > 0)
    // Verify dataset-specific chart/aggregation prompts mention real columns
    if (/(bar chart|scatter chart|histogram|highest|average|total)/i.test(q)) {
      const mentionsExistingColumn = allowedColumns.some((col) => q.includes(col))
      assert.equal(
        mentionsExistingColumn,
        true,
        `Expected question to reference an existing column from [${allowedColumns.join(', ')}]: "${q}"`
      )
    }
  }
}

test('no uploaded dataset returns generic tool-aligned suggestions without Superstore names', () => {
  for (const input of [null, undefined, {}, { fileName: '' }]) {
    const questions = generateSuggestedQuestions(input)
    assert.ok(questions.length >= 1 && questions.length <= 4)
    assertNoUnsupportedOperations(questions)
    for (const q of questions) {
      assert.doesNotMatch(q, /\b(sales|profit|region|superstore)\b/i)
    }
  }
})

test('Superstore-like dataset generates relevant chart and aggregation prompts skipping IDs', () => {
  const dataset = {
    fileName: 'orders.csv',
    totalRows: 1000,
    missingValues: 0,
    backendReport: {
      rows: 1000,
      column_names: ['Row ID', 'Order ID', 'Postal Code', 'Region', 'Category', 'Sales', 'Profit'],
      data_types: {
        'Row ID': 'int64',
        'Order ID': 'object',
        'Postal Code': 'int64',
        Region: 'object',
        Category: 'object',
        Sales: 'float64',
        Profit: 'float64',
      },
      missing_values: { 'Row ID': 0, 'Order ID': 0, 'Postal Code': 0, Region: 0, Category: 0, Sales: 0, Profit: 0 },
      numerical_analysis: {
        'Row ID': { count: 1000, std: 288.8 },
        'Postal Code': { count: 1000, std: 32000.1 },
        Sales: { count: 1000, std: 623.2 },
        Profit: { count: 1000, std: 234.3 },
      },
      categorical_analysis: {
        'Order ID': { unique_values: 950, most_frequent: 'CA-1001', most_frequent_count: 2 },
        Region: { unique_values: 4, most_frequent: 'West', most_frequent_count: 320 },
        Category: { unique_values: 3, most_frequent: 'Office Supplies', most_frequent_count: 600 },
      },
      correlation_analysis: {
        Sales: { Sales: 1.0, Profit: 0.48, 'Row ID': 0.01 },
        Profit: { Sales: 0.48, Profit: 1.0, 'Row ID': 0.02 },
        'Row ID': { Sales: 0.01, Profit: 0.02, 'Row ID': 1.0 },
      },
    },
  }

  const questions = generateSuggestedQuestions(dataset)
  assertNoUnsupportedOperations(questions)
  assertOnlyExistingColumns(
    questions,
    ['Region', 'Category', 'Sales', 'Profit'],
    ['Row ID', 'Order ID', 'Postal Code']
  )
  assert.ok(questions.some((q) => q.includes('Sales') && q.includes('Profit')))
  assert.ok(questions.some((q) => q.includes('Category') || q.includes('Region')))
})

test('e-commerce-like dataset uses real columns and avoids Superstore terms', () => {
  const dataset = {
    fileName: 'ecommerce.csv',
    totalRows: 500,
    missingValues: 12,
    backendReport: {
      rows: 500,
      column_names: ['order_id', 'customer_email', 'phone_number', 'payment_method', 'order_value', 'units_sold'],
      data_types: {
        order_id: 'int64',
        customer_email: 'object',
        phone_number: 'object',
        payment_method: 'object',
        order_value: 'float64',
        units_sold: 'int64',
      },
      missing_values: { order_id: 0, customer_email: 5, phone_number: 7, payment_method: 0, order_value: 0, units_sold: 0 },
      numerical_analysis: {
        order_id: { count: 500, std: 144.4 },
        order_value: { count: 500, std: 89.2 },
        units_sold: { count: 500, std: 2.1 },
      },
      categorical_analysis: {
        customer_email: { unique_values: 495, most_frequent: 'a@example.com', most_frequent_count: 2 },
        phone_number: { unique_values: 490, most_frequent: '555-0100', most_frequent_count: 2 },
        payment_method: { unique_values: 4, most_frequent: 'Card', most_frequent_count: 280 },
      },
      correlation_analysis: {
        order_value: { order_value: 1.0, units_sold: 0.72 },
        units_sold: { order_value: 0.72, units_sold: 1.0 },
      },
    },
  }

  const questions = generateSuggestedQuestions(dataset)
  assertNoUnsupportedOperations(questions)
  assertOnlyExistingColumns(
    questions,
    ['payment_method', 'order_value', 'units_sold'],
    ['Sales', 'Profit', 'Region', 'order_id', 'customer_email', 'phone_number']
  )
  assert.ok(questions.some((q) => q.includes('payment_method')))
  assert.ok(questions.some((q) => q.includes('missing values')))
})

test('student performance dataset uses strongest correlation pair and average for scores', () => {
  const dataset = {
    fileName: 'students.csv',
    totalRows: 300,
    missingValues: 0,
    backendReport: {
      rows: 300,
      column_names: ['studentId', 'zip_code', 'major', 'math_score', 'reading_score', 'study_hours'],
      data_types: {
        studentId: 'int64',
        zip_code: 'int64',
        major: 'object',
        math_score: 'float64',
        reading_score: 'float64',
        study_hours: 'float64',
      },
      numerical_analysis: {
        studentId: { count: 300, std: 86.7 },
        zip_code: { count: 300, std: 15000 },
        math_score: { count: 300, std: 12.4 },
        reading_score: { count: 300, std: 11.2 },
        study_hours: { count: 300, std: 3.1 },
      },
      categorical_analysis: {
        major: { unique_values: 5, most_frequent: 'CS', most_frequent_count: 90 },
      },
      correlation_analysis: {
        math_score: { math_score: 1.0, reading_score: 0.25, study_hours: 0.86 },
        reading_score: { math_score: 0.25, reading_score: 1.0, study_hours: 0.31 },
        study_hours: { math_score: 0.86, reading_score: 0.31, study_hours: 1.0 },
      },
    },
  }

  const questions = generateSuggestedQuestions(dataset)
  assertNoUnsupportedOperations(questions)
  assertOnlyExistingColumns(
    questions,
    ['major', 'math_score', 'reading_score', 'study_hours'],
    ['Sales', 'Profit', 'Region', 'studentId', 'zip_code']
  )
  assert.ok(questions.some((q) => q.includes('math_score') && q.includes('study_hours')))
  assert.ok(questions.some((q) => q.includes('average math_score')))
})

test('dataset with only numeric columns avoids bar charts and suggests scatter/correlation/histogram', () => {
  const dataset = {
    fileName: 'sensors.csv',
    totalRows: 200,
    backendReport: {
      rows: 200,
      column_names: ['voltage', 'current', 'temperature'],
      data_types: { voltage: 'float64', current: 'float64', temperature: 'float64' },
      numerical_analysis: {
        voltage: { count: 200, std: 1.2 },
        current: { count: 200, std: 0.4 },
        temperature: { count: 200, std: 5.5 },
      },
      categorical_analysis: {},
      correlation_analysis: {
        voltage: { voltage: 1.0, current: 0.91, temperature: 0.1 },
        current: { voltage: 0.91, current: 1.0, temperature: 0.15 },
        temperature: { voltage: 0.1, current: 0.15, temperature: 1.0 },
      },
    },
  }

  const questions = generateSuggestedQuestions(dataset)
  assertNoUnsupportedOperations(questions)
  assertOnlyExistingColumns(questions, ['voltage', 'current', 'temperature'], ['Sales', 'Profit', 'Region'])
  assert.ok(questions.every((q) => !q.toLowerCase().includes('bar chart')))
  assert.ok(questions.some((q) => q.includes('scatter chart')))
  assert.ok(questions.some((q) => q.includes('correlations')))
  assert.ok(questions.some((q) => q.includes('histogram')))
})

test('dataset with only categorical columns avoids numeric charts and suggests count/filter/summary', () => {
  const dataset = {
    fileName: 'survey.csv',
    totalRows: 120,
    backendReport: {
      rows: 120,
      column_names: ['department', 'shift'],
      data_types: { department: 'object', shift: 'object' },
      numerical_analysis: {},
      categorical_analysis: {
        department: { unique_values: 4, most_frequent: 'Engineering', most_frequent_count: 50 },
        shift: { unique_values: 3, most_frequent: 'Day', most_frequent_count: 70 },
      },
      correlation_analysis: {},
    },
  }

  const questions = generateSuggestedQuestions(dataset)
  assertNoUnsupportedOperations(questions)
  assertOnlyExistingColumns(questions, ['department', 'shift'], ['Sales', 'Profit', 'Region'])
  assert.ok(questions.every((q) => !/(bar chart|scatter chart|histogram)/i.test(q)))
  assert.ok(questions.some((q) => q.includes('count')))
  assert.ok(questions.some((q) => q.includes('Day')))
})

test('one-column dataset handles single numeric or single categorical column gracefully', () => {
  const singleNumeric = {
    fileName: 'heights.csv',
    totalRows: 50,
    backendReport: {
      rows: 50,
      column_names: ['height_cm'],
      data_types: { height_cm: 'float64' },
      numerical_analysis: { height_cm: { count: 50, std: 8.3 } },
      categorical_analysis: {},
      correlation_analysis: {},
    },
  }
  const numQuestions = generateSuggestedQuestions(singleNumeric)
  assertNoUnsupportedOperations(numQuestions)
  assertOnlyExistingColumns(numQuestions, ['height_cm'], ['Sales', 'Profit', 'Region'])
  assert.ok(numQuestions.some((q) => q.includes('histogram of height_cm')))
  assert.ok(numQuestions.every((q) => !q.includes('scatter chart') && !q.includes('bar chart')))

  const singleCat = {
    fileName: 'colors.csv',
    totalRows: 30,
    backendReport: {
      rows: 30,
      column_names: ['color'],
      data_types: { color: 'object' },
      numerical_analysis: {},
      categorical_analysis: { color: { unique_values: 3, most_frequent: 'Blue', most_frequent_count: 15 } },
      correlation_analysis: {},
    },
  }
  const catQuestions = generateSuggestedQuestions(singleCat)
  assertNoUnsupportedOperations(catQuestions)
  assertOnlyExistingColumns(catQuestions, ['color'], ['Sales', 'Profit', 'Region'])
  assert.ok(catQuestions.some((q) => q.includes('color')))
})

test('falls back to columnNames and dataTypes when backendReport is missing or partial', () => {
  const fallbackDataset = {
    fileName: 'partial.csv',
    columnNames: ['team', 'latency_ms'],
    dataTypes: { team: 'object', latency_ms: 'float64' },
  }
  const questions = generateSuggestedQuestions(fallbackDataset)
  assertNoUnsupportedOperations(questions)
  assertOnlyExistingColumns(questions, ['team', 'latency_ms'], ['Sales', 'Profit', 'Region'])
  assert.ok(questions.some((q) => q.includes('latency_ms') && q.includes('team')))

  // Incomplete/corrupt shapes must never throw
  assert.doesNotThrow(() => generateSuggestedQuestions({ backendReport: null, columnNames: [123, null] }))
  assert.doesNotThrow(() => generateSuggestedQuestions({ backendReport: { correlation_analysis: 'invalid' } }))
})

test('excludes identifier-like columns flagged by name or backend intelligence', () => {
  const dataset = {
    fileName: 'contacts.csv',
    totalRows: 100,
    backendReport: {
      rows: 100,
      column_names: ['user_id', 'custom_ref', 'zip_code', 'phone_number', 'age'],
      data_types: {
        user_id: 'int64',
        custom_ref: 'int64',
        zip_code: 'int64',
        phone_number: 'object',
        age: 'int64',
      },
      missing_value_intelligence: {
        columns: {
          custom_ref: { is_numeric: true, is_identifier: true },
        },
      },
      numerical_analysis: {
        user_id: { count: 100, std: 29 },
        custom_ref: { count: 100, std: 500 },
        zip_code: { count: 100, std: 9000 },
        age: { count: 100, std: 12 },
      },
      categorical_analysis: {
        phone_number: { unique_values: 5, most_frequent: '555-0100', most_frequent_count: 20 },
      },
    },
  }

  const questions = generateSuggestedQuestions(dataset)
  assertNoUnsupportedOperations(questions)
  assertOnlyExistingColumns(
    questions,
    ['age'],
    ['user_id', 'custom_ref', 'zip_code', 'phone_number']
  )
  assert.ok(questions.some((q) => q.includes('age')))
})

test('avoids high-cardinality categorical columns when choosing grouping suggestions', () => {
  const dataset = {
    fileName: 'transactions.csv',
    totalRows: 200,
    backendReport: {
      rows: 200,
      column_names: ['merchant_note', 'customer_name', 'channel', 'amount'],
      data_types: {
        merchant_note: 'object',
        customer_name: 'object',
        channel: 'object',
        amount: 'float64',
      },
      numerical_analysis: {
        amount: { count: 200, std: 45.0 },
      },
      categorical_analysis: {
        merchant_note: { unique_values: 185, most_frequent: 'Note 1', most_frequent_count: 2 },
        customer_name: { unique_values: 150, most_frequent: 'Alex', most_frequent_count: 3 },
        channel: { unique_values: 3, most_frequent: 'Web', most_frequent_count: 110 },
      },
    },
  }

  const questions = generateSuggestedQuestions(dataset)
  assertNoUnsupportedOperations(questions)
  assertOnlyExistingColumns(
    questions,
    ['channel', 'amount'],
    ['merchant_note', 'customer_name']
  )
  assert.ok(questions.some((q) => q.includes('channel')))

  // When ALL categorical columns are high-cardinality, skip bar chart grouping
  const onlyHighCard = {
    fileName: 'notes.csv',
    totalRows: 100,
    backendReport: {
      rows: 100,
      column_names: ['comment', 'amount'],
      data_types: { comment: 'object', amount: 'float64' },
      numerical_analysis: { amount: { count: 100, std: 20 } },
      categorical_analysis: { comment: { unique_values: 99, most_frequent: 'hi', most_frequent_count: 2 } },
    },
  }
  const highCardQuestions = generateSuggestedQuestions(onlyHighCard)
  assertOnlyExistingColumns(highCardQuestions, ['amount'], ['comment'])
  assert.ok(highCardQuestions.every((q) => !q.toLowerCase().includes('bar chart')))
})
