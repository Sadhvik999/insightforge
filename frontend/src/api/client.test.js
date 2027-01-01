import test from 'node:test'
import assert from 'node:assert/strict'
import {
  inspectDataset,
  cleanDataset,
  downloadCleanedDataset,
  analyzeDataset,
  createAISession,
  ensureServerSession,
  clearAndRenewAISession,
  testAIProviderConnection,
  saveAIProviderConfiguration,
  clearAIProviderConfiguration,
  getCurrentAIProviderConfiguration,
} from './client.js'

test('cleanDataset - rejects when no file is provided', async () => {
  await assert.rejects(
    () => cleanDataset(null),
    { message: 'No dataset file provided for cleaning.' }
  )
})

test('cleanDataset - rejects non-csv files', async () => {
  const file = new File(['dummy content'], 'report.xlsx', { type: 'application/vnd.ms-excel' })
  await assert.rejects(
    () => cleanDataset(file),
    { message: 'Only CSV files are supported (.csv).' }
  )
})

test('cleanDataset - successful API response handling', async () => {
  const mockResponseData = {
    original_rows: 100,
    cleaned_rows: 98,
    columns: ['ID', 'Value', 'Date'],
    cleaning_report: {
      duplicates_removed: 2,
      duplicates_before: { duplicate_count: 2, duplicate_percentage: 2.0 },
      missing_before: { ID: { missing_count: 0 }, Value: { missing_count: 1 } },
      missing_after: { ID: { missing_count: 0 }, Value: { missing_count: 0 } },
      outliers: { Value: { outlier_count: 3, lower_bound: -5, upper_bound: 25 } },
      converted_date_columns: ['Date'],
      numerical_values_filled: { Value: 1 },
      categorical_values_filled: {},
      missing_value_intelligence: {
        threshold: 75.0,
        columns_actually_removed: ['Old_Sparse'],
        columns_preserved: ['ID', 'Value', 'Date'],
        high_missingness_columns: ['Old_Sparse'],
      },
    },
  }

  let capturedBody = null
  const originalFetch = globalThis.fetch
  globalThis.fetch = async (url, options) => {
    assert.match(url, /\/clean$/)
    assert.equal(options.method, 'POST')
    assert.ok(options.body instanceof FormData)
    assert.ok(options.body.get('file') instanceof File)
    capturedBody = options.body

    return {
      ok: true,
      status: 200,
      json: async () => mockResponseData,
    }
  }

  try {
    const originalFile = new File(['ID,Value,Date\n1,10,2023-01-01'], 'data.csv', { type: 'text/csv' })
    const result = await cleanDataset(originalFile, {
      threshold: 80,
      numericalStrategy: 'mean',
      outlierTreatment: 'cap',
      removeDuplicates: false,
      approvedDropColumns: ['Old_Sparse'],
    })

    assert.equal(result.original_rows, 100)
    assert.equal(result.cleaned_rows, 98)
    assert.equal(result.cleaning_report.duplicates_removed, 2)
    assert.equal(result.cleaning_report.numerical_values_filled.Value, 1)

    // Verify formData parameters sent
    assert.equal(capturedBody.get('threshold'), '80')
    assert.equal(capturedBody.get('numerical_strategy'), 'mean')
    assert.equal(capturedBody.get('outlier_treatment'), 'cap')
    assert.equal(capturedBody.get('remove_duplicates'), 'false')
    assert.equal(capturedBody.get('approved_drop_columns'), '["Old_Sparse"]')

    // Verify original file remains available and untouched
    assert.equal(originalFile.name, 'data.csv')
    assert.equal(originalFile.size, 29)
    const text = await originalFile.text()
    assert.equal(text, 'ID,Value,Date\n1,10,2023-01-01')
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('cleanDataset - API error handling (400 Bad Request)', async () => {
  const originalFetch = globalThis.fetch
  globalThis.fetch = async () => ({
    ok: false,
    status: 400,
    json: async () => ({ detail: 'Only CSV files are supported' }),
  })

  try {
    const file = new File(['bad'], 'test.csv', { type: 'text/csv' })
    await assert.rejects(
      () => cleanDataset(file),
      (err) => {
        assert.equal(err.status, 400)
        assert.match(err.message, /Only CSV files are supported/)
        return true
      }
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('cleanDataset - API error handling (500 Server Error)', async () => {
  const originalFetch = globalThis.fetch
  globalThis.fetch = async () => ({
    ok: false,
    status: 500,
    json: async () => ({ detail: 'Internal Pandas Parser Error' }),
  })

  try {
    const file = new File(['bad'], 'test.csv', { type: 'text/csv' })
    await assert.rejects(
      () => cleanDataset(file),
      (err) => {
        assert.equal(err.status, 500)
        assert.match(err.message, /Internal Pandas Parser Error/)
        return true
      }
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('cleanDataset - network connection error formatting', async () => {
  const originalFetch = globalThis.fetch
  globalThis.fetch = async () => {
    throw new TypeError('Failed to fetch')
  }

  try {
    const file = new File(['content'], 'test.csv', { type: 'text/csv' })
    await assert.rejects(
      () => cleanDataset(file),
      /Backend Unavailable: Unable to connect to InsightForge API/
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

// ============================================================================
// Cleaned Dataset Download Tests
// ============================================================================

test('downloadCleanedDataset - 1. successfully handles a CSV Blob and triggers browser download', async () => {
  const csvContent = 'ID,Name,Score\n1,Alice,95\n2,Bob,88\n'
  const mockBlob = new Blob([csvContent], { type: 'text/csv' })

  let clicked = false
  let createdUrl = null
  let revokedUrl = null
  let appendedChild = null
  let removedChild = null

  // Mock DOM environment
  const originalWindow = globalThis.window
  const originalDocument = globalThis.document

  globalThis.window = {
    URL: {
      createObjectURL: (blob) => {
        assert.equal(blob, mockBlob)
        createdUrl = 'blob:http://localhost:5173/mock-uuid-123'
        return createdUrl
      },
      revokeObjectURL: (url) => {
        revokedUrl = url
      },
    },
  }

  const mockAnchor = {
    style: {},
    href: '',
    download: '',
    click: () => {
      clicked = true
    },
  }

  globalThis.document = {
    createElement: (tag) => {
      assert.equal(tag, 'a')
      return mockAnchor
    },
    body: {
      appendChild: (el) => {
        appendedChild = el
      },
      removeChild: (el) => {
        removedChild = el
      },
    },
  }

  const originalFetch = globalThis.fetch
  globalThis.fetch = async (url) => {
    assert.match(url, /\/clean\/download\/test-id-1$/)
    return {
      ok: true,
      status: 200,
      headers: new Headers({
        'content-type': 'text/csv; charset=utf-8',
        'content-disposition': 'attachment; filename="students_cleaned.csv"',
      }),
      blob: async () => mockBlob,
    }
  }

  try {
    const result = await downloadCleanedDataset('/clean/download/test-id-1', 'fallback.csv')

    assert.equal(result.success, true)
    assert.equal(result.filename, 'students_cleaned.csv')
    assert.equal(result.blob, mockBlob)

    // Verify browser DOM download actions
    assert.equal(clicked, true)
    assert.equal(mockAnchor.download, 'students_cleaned.csv')
    assert.equal(mockAnchor.href, 'blob:http://localhost:5173/mock-uuid-123')
    assert.equal(appendedChild, mockAnchor)
    assert.equal(removedChild, mockAnchor)
    assert.equal(revokedUrl, 'blob:http://localhost:5173/mock-uuid-123')
  } finally {
    globalThis.fetch = originalFetch
    globalThis.window = originalWindow
    globalThis.document = originalDocument
  }
})

test('downloadCleanedDataset - 2. correct filename is used (header vs fallback vs default)', async () => {
  const originalFetch = globalThis.fetch

  try {
    // Case A: Content-Disposition header provided
    globalThis.fetch = async () => ({
      ok: true,
      status: 200,
      headers: new Headers({
        'content-disposition': 'attachment; filename="custom_report_cleaned.csv"',
      }),
      blob: async () => new Blob(['data'], { type: 'text/csv' }),
    })
    const resA = await downloadCleanedDataset('test-id-a', 'fallback.csv')
    assert.equal(resA.filename, 'custom_report_cleaned.csv')

    // Case B: No header, fallback provided
    globalThis.fetch = async () => ({
      ok: true,
      status: 200,
      headers: new Headers(),
      blob: async () => new Blob(['data'], { type: 'text/csv' }),
    })
    const resB = await downloadCleanedDataset('test-id-b', 'my_sales_cleaned.csv')
    assert.equal(resB.filename, 'my_sales_cleaned.csv')

    // Case C: Neither provided -> defaults to 'cleaned_dataset.csv'
    const resC = await downloadCleanedDataset('test-id-c')
    assert.equal(resC.filename, 'cleaned_dataset.csv')
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('downloadCleanedDataset - 3. server errors are handled (404 expired & 500 server error)', async () => {
  const originalFetch = globalThis.fetch

  try {
    // 404 Expired or not found
    globalThis.fetch = async () => ({
      ok: false,
      status: 404,
      json: async () => ({ detail: 'Download not found or has expired.' }),
    })

    await assert.rejects(
      () => downloadCleanedDataset('expired-id'),
      (err) => {
        assert.equal(err.status, 404)
        assert.match(err.message, /expired/i)
        return true
      }
    )

    // 500 Server error
    globalThis.fetch = async () => ({
      ok: false,
      status: 500,
      json: async () => ({ detail: 'Filesystem read error on server.' }),
    })

    await assert.rejects(
      () => downloadCleanedDataset('error-id'),
      (err) => {
        assert.equal(err.status, 500)
        assert.match(err.message, /Filesystem read error/i)
        return true
      }
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('downloadCleanedDataset - 4. network failures are formatted with diagnostic guidance', async () => {
  const originalFetch = globalThis.fetch
  globalThis.fetch = async () => {
    throw new TypeError('Failed to fetch')
  }

  try {
    await assert.rejects(
      () => downloadCleanedDataset('/clean/download/any-id'),
      /Backend Unavailable: Unable to connect to InsightForge API/
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('download state - 5. download button is disabled before cleaning', () => {
  // Logic from DataCleaningPanel:
  // const hasDownloadRef = Boolean(cleaningResult && (cleaningResult.download_url || cleaningResult.download_id))
  // const canDownload = Boolean(hasDownloadRef && !isDownloading)

  const isDownloading = false

  // Case A: cleaningResult is null (before cleaning run)
  const resultNull = null
  const canDownloadBefore = Boolean(
    resultNull && (resultNull.download_url || resultNull.download_id) && !isDownloading
  )
  assert.equal(canDownloadBefore, false)

  // Case B: cleaningResult is empty object
  const resultEmpty = {}
  const canDownloadEmpty = Boolean(
    resultEmpty && (resultEmpty.download_url || resultEmpty.download_id) && !isDownloading
  )
  assert.equal(canDownloadEmpty, false)
})

test('download state - 6. download button is enabled after successful cleaning', () => {
  const isDownloading = false

  // After successful cleaning
  const cleaningResult = {
    original_rows: 100,
    cleaned_rows: 95,
    download_id: 'abc1234567890abcdef',
    download_url: '/clean/download/abc1234567890abcdef',
    download_filename: 'sales_cleaned.csv',
  }

  const hasDownloadRef = Boolean(
    cleaningResult && (cleaningResult.download_url || cleaningResult.download_id)
  )
  const canDownload = Boolean(hasDownloadRef && !isDownloading)

  assert.equal(canDownload, true)

  // While downloading, button is disabled to prevent repeated clicks
  const canDownloadWhileActive = Boolean(hasDownloadRef && !true)
  assert.equal(canDownloadWhileActive, false)
})

test('download state - 7. re-running cleaning updates the download reference', async () => {
  let callCount = 0
  const originalFetch = globalThis.fetch

  globalThis.fetch = async () => {
    callCount++
    return {
      ok: true,
      status: 200,
      json: async () => ({
        original_rows: 50,
        cleaned_rows: 50,
        download_id: `run-${callCount}-id`,
        download_url: `/clean/download/run-${callCount}-id`,
        download_filename: `run_${callCount}_cleaned.csv`,
        columns: ['A', 'B'],
        cleaning_report: {},
      }),
    }
  }

  try {
    const file = new File(['A,B\n1,2'], 'data.csv', { type: 'text/csv' })

    // First cleaning run
    const firstResult = await cleanDataset(file)
    assert.equal(firstResult.download_id, 'run-1-id')
    assert.equal(firstResult.download_url, '/clean/download/run-1-id')

    // Second cleaning run (e.g. user changed threshold from 75 to 80 and re-ran)
    const secondResult = await cleanDataset(file, { threshold: 80 })
    assert.equal(secondResult.download_id, 'run-2-id')
    assert.equal(secondResult.download_url, '/clean/download/run-2-id')
    assert.notEqual(firstResult.download_id, secondResult.download_id)
  } finally {
    globalThis.fetch = originalFetch
  }
})

// ============================================================================
// Multi-User AI Provider Configuration (BYOK) Tests
// ============================================================================

test('analyzeDataset - includes session_id in FormData when provided', async () => {
  const originalFetch = globalThis.fetch
  let capturedBody = null

  globalThis.fetch = async (url, options) => {
    assert.match(url, /\/analyze$/)
    assert.equal(options.method, 'POST')
    assert.ok(options.body instanceof FormData)
    capturedBody = options.body
    return {
      ok: true,
      status: 200,
      json: async () => ({
        text: 'Analysis result',
        conversation_id: 'conv-123',
      }),
    }
  }

  try {
    const res = await analyzeDataset({
      question: 'What is the average sales?',
      conversationId: 'conv-123',
      sessionId: 'user-session-abc',
    })

    assert.equal(res.conversation_id, 'conv-123')
    assert.equal(capturedBody.get('question'), 'What is the average sales?')
    assert.equal(capturedBody.get('conversation_id'), 'conv-123')
    assert.equal(capturedBody.get('session_id'), 'user-session-abc')
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('analyzeDataset - does not retry unauthenticated on 400 or 401 session errors', async () => {
  const originalFetch = globalThis.fetch
  let calls = 0

  globalThis.fetch = async () => {
    calls++
    return {
      ok: false,
      status: calls === 1 ? 400 : 401,
      json: async () => ({
        detail: 'Invalid or unissued session token. Please obtain a valid session from /config/session.',
      }),
    }
  }

  try {
    await assert.rejects(
      () =>
        analyzeDataset({
          question: 'Plot sales distribution',
          sessionId: 'stale-token-1234',
        }),
      (err) => err.status === 400 && /Invalid or unissued session token/.test(err.message)
    )
    assert.equal(calls, 1)

    await assert.rejects(
      () =>
        analyzeDataset({
          question: 'Plot sales distribution',
          sessionId: 'stale-token-1234',
        }),
      (err) => err.status === 401 && /Invalid or unissued session token/.test(err.message)
    )
    assert.equal(calls, 2)
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('ensureServerSession + analyzeDataset - obtains/reuses/deduplicates session and blocks analyze on failure', async () => {
  const originalFetch = globalThis.fetch
  let sessionCalls = 0
  let analyzeCalls = 0
  let lastAnalyzeHeader = null
  let lastAnalyzeFormSession = null
  let resolveSession = null
  let appSessionId = null
  const setAppSession = (id) => {
    appSessionId = id
  }

  globalThis.fetch = async (url, options = {}) => {
    if (url.endsWith('/config/session')) {
      sessionCalls += 1
      return new Promise((resolve) => {
        resolveSession = () =>
          resolve({
            ok: true,
            status: 200,
            json: async () => ({ session_id: 'analyst-shared-session-42' }),
          })
      })
    }
    if (url.endsWith('/analyze')) {
      analyzeCalls += 1
      lastAnalyzeHeader = options.headers?.['X-Session-ID'] || null
      lastAnalyzeFormSession = options.body?.get('session_id') || null
      return {
        ok: true,
        status: 200,
        json: async () => ({ summary: 'OK', conversation_id: 'conv-shared' }),
      }
    }
    throw new Error(`Unexpected URL: ${url}`)
  }

  try {
    // 1. Concurrent session creation (e.g. App mount + AnalystPanel submit) deduplicates to 1 call
    const pOther = ensureServerSession(appSessionId, setAppSession)
    const pAnalyst = ensureServerSession(appSessionId, setAppSession)
    assert.equal(sessionCalls, 1)
    resolveSession()
    const [otherId, analystId] = await Promise.all([pOther, pAnalyst])
    assert.equal(otherId, 'analyst-shared-session-42')
    assert.equal(analystId, 'analyst-shared-session-42')
    assert.equal(appSessionId, 'analyst-shared-session-42')

    const res1 = await analyzeDataset({ question: 'Summary', sessionId: analystId })
    assert.equal(res1.conversation_id, 'conv-shared')
    assert.equal(lastAnalyzeHeader, 'analyst-shared-session-42')
    assert.equal(lastAnalyzeFormSession, 'analyst-shared-session-42')

    // 2. Subsequent analyze reuses existing session without calling /config/session again
    const reusedId = await ensureServerSession(appSessionId, setAppSession)
    assert.equal(reusedId, 'analyst-shared-session-42')
    assert.equal(sessionCalls, 1)
    await analyzeDataset({ question: 'Follow-up', conversationId: 'conv-shared', sessionId: reusedId })
    assert.equal(analyzeCalls, 2)
    assert.equal(lastAnalyzeHeader, 'analyst-shared-session-42')

    // 3. Failed session creation prevents /analyze from being called
    appSessionId = null
    globalThis.fetch = async (url) => {
      if (url.endsWith('/config/session')) {
        return { ok: false, status: 503, json: async () => ({ detail: 'Capacity reached' }) }
      }
      analyzeCalls += 1
      throw new Error('/analyze must not be called when session creation fails')
    }

    const beforeFailAnalyzeCount = analyzeCalls
    await assert.rejects(
      async () => {
        const sid = await ensureServerSession(appSessionId, setAppSession)
        await analyzeDataset({ question: 'Blocked', sessionId: sid })
      },
      (err) => err.status === 503 && /Capacity reached/.test(err.message)
    )
    assert.equal(analyzeCalls, beforeFailAnalyzeCount)
    assert.equal(appSessionId, null)
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('testAIProviderConnection - sends configuration to /config/test', async () => {
  const originalFetch = globalThis.fetch
  let capturedUrl = null
  let capturedHeaders = null
  let capturedBody = null

  globalThis.fetch = async (url, options) => {
    capturedUrl = url
    capturedHeaders = options.headers
    capturedBody = JSON.parse(options.body)
    return {
      ok: true,
      status: 200,
      json: async () => ({
        success: true,
        message: 'Successfully connected to OpenAI',
        provider: 'openai_compatible',
      }),
    }
  }

  try {
    const res = await testAIProviderConnection({
      sessionId: 'session-valid-token-12345',
      provider: 'openai_compatible',
      apiKey: 'sk-test-mock-key-12345',
      model: 'gpt-4o-mini',
      baseUrl: 'https://api.openai.com/v1',
    })

    assert.match(capturedUrl, /\/config\/test$/)
    assert.equal(capturedHeaders['X-Session-ID'], 'session-valid-token-12345')
    assert.equal(capturedBody.session_id, 'session-valid-token-12345')
    assert.equal(capturedBody.provider, 'openai_compatible')
    assert.equal(capturedBody.api_key, 'sk-test-mock-key-12345')
    assert.equal(capturedBody.model, 'gpt-4o-mini')
    assert.equal(capturedBody.base_url, 'https://api.openai.com/v1')
    assert.equal(res.success, true)
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('testAIProviderConnection - formats connection failures', async () => {
  const originalFetch = globalThis.fetch

  globalThis.fetch = async () => ({
    ok: false,
    status: 400,
    json: async () => ({ detail: 'Invalid API key or unauthorized' }),
  })

  try {
    await assert.rejects(
      () =>
        testAIProviderConnection({
          provider: 'openai_compatible',
          apiKey: 'invalid-key',
        }),
      { message: 'Invalid API key or unauthorized' }
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('testAIProviderConnection - supports Custom API with Base URL and model', async () => {
  const originalFetch = globalThis.fetch
  let capturedBody = null

  globalThis.fetch = async (url, options) => {
    capturedBody = JSON.parse(options.body)
    return {
      ok: true,
      status: 200,
      json: async () => ({
        success: true,
        message: 'Successfully connected to Custom API',
        provider: 'custom',
      }),
    }
  }

  try {
    const res = await testAIProviderConnection({
      provider: 'custom',
      baseUrl: 'https://custom-proxy.internal/v1',
      model: 'my-custom-model',
      apiKey: 'custom-secret-key',
    })

    assert.equal(capturedBody.provider, 'custom')
    assert.equal(capturedBody.base_url, 'https://custom-proxy.internal/v1')
    assert.equal(capturedBody.model, 'my-custom-model')
    assert.equal(capturedBody.api_key, 'custom-secret-key')
    assert.equal(res.success, true)
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('saveAIProviderConfiguration - supports Custom API with custom endpoint and model', async () => {
  const originalFetch = globalThis.fetch
  let capturedBody = null

  globalThis.fetch = async (url, options) => {
    capturedBody = JSON.parse(options.body)
    return {
      ok: true,
      status: 200,
      json: async () => ({
        success: true,
        session_id: 'session-custom-1',
        config: {
          provider: 'custom',
          model: 'qwen2.5-coder-32b',
          base_url: 'https://vllm.infra.corp/v1',
          has_api_key: true,
          masked_key: '••••••••1234',
        },
      }),
    }
  }

  try {
    const res = await saveAIProviderConfiguration({
      sessionId: 'session-custom-1',
      provider: 'custom',
      baseUrl: 'https://vllm.infra.corp/v1',
      model: 'qwen2.5-coder-32b',
      apiKey: 'bearer-key-1234',
    })

    assert.equal(capturedBody.session_id, 'session-custom-1')
    assert.equal(capturedBody.provider, 'custom')
    assert.equal(capturedBody.base_url, 'https://vllm.infra.corp/v1')
    assert.equal(capturedBody.model, 'qwen2.5-coder-32b')
    assert.equal(capturedBody.api_key, 'bearer-key-1234')
    assert.equal(res.config.provider, 'custom')
    assert.equal(res.config.has_api_key, true)
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('saveAIProviderConfiguration - requires sessionId and transmits credentials securely to backend', async () => {
  await assert.rejects(
    () => saveAIProviderConfiguration({ provider: 'ollama' }),
    { message: 'A session ID is required to configure AI credentials.' }
  )

  const originalFetch = globalThis.fetch
  let capturedBody = null
  let capturedHeaders = null

  // Ensure localStorage is empty / not used
  const originalLocalStorage = globalThis.localStorage
  let storageAccessed = false
  globalThis.localStorage = {
    setItem: () => {
      storageAccessed = true
    },
    getItem: () => null,
  }

  globalThis.fetch = async (url, options) => {
    assert.match(url, /\/config\/save$/)
    capturedHeaders = options?.headers
    capturedBody = JSON.parse(options.body)
    return {
      ok: true,
      status: 200,
      json: async () => ({
        success: true,
        session_id: 'session-xyz',
        config: {
          provider: 'groq',
          model: 'llama-3.3-70b-versatile',
          has_api_key: true,
          masked_key: 'gsk_...7890',
        },
      }),
    }
  }

  try {
    const res = await saveAIProviderConfiguration({
      sessionId: 'session-xyz',
      provider: 'groq',
      apiKey: 'gsk_secret1234567890',
      model: 'llama-3.3-70b-versatile',
    })

    assert.equal(capturedHeaders?.['X-Session-ID'], 'session-xyz')
    assert.equal(capturedBody.session_id, 'session-xyz')
    assert.equal(capturedBody.provider, 'groq')
    assert.equal(capturedBody.api_key, 'gsk_secret1234567890')
    assert.equal(res.config.has_api_key, true)
    assert.equal(storageAccessed, false, 'API key must never be written to localStorage')
  } finally {
    globalThis.fetch = originalFetch
    globalThis.localStorage = originalLocalStorage
  }
})

test('clearAIProviderConfiguration - clears session config and sends X-Session-ID header', async () => {
  await assert.rejects(
    () => clearAIProviderConfiguration(''),
    { message: 'A session ID is required to clear AI configuration.' }
  )

  const originalFetch = globalThis.fetch
  let capturedBody = null
  let capturedHeaders = null

  globalThis.fetch = async (url, options) => {
    assert.match(url, /\/config\/clear$/)
    capturedHeaders = options?.headers
    capturedBody = JSON.parse(options.body)
    return {
      ok: true,
      status: 200,
      json: async () => ({
        success: true,
        message: 'Session configuration cleared. Reverted to default local Ollama.',
      }),
    }
  }

  try {
    const res = await clearAIProviderConfiguration('session-xyz')
    assert.equal(capturedHeaders?.['X-Session-ID'], 'session-xyz')
    assert.equal(capturedBody.session_id, 'session-xyz')
    assert.equal(res.success, true)
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('getCurrentAIProviderConfiguration - transmits session_id via X-Session-ID header without query params', async () => {
  const originalFetch = globalThis.fetch
  let capturedUrl = null
  let capturedHeaders = null

  globalThis.fetch = async (url, options) => {
    capturedUrl = url
    capturedHeaders = options?.headers
    return {
      ok: true,
      status: 200,
      json: async () => ({
        session_id: 'session-xyz',
        config: {
          provider: 'ollama',
          model: 'qwen2.5:1.5b',
          has_api_key: false,
          masked_key: null,
        },
      }),
    }
  }

  try {
    const res = await getCurrentAIProviderConfiguration('session-xyz')
    assert.match(capturedUrl, /\/config\/current$/)
    assert.ok(!capturedUrl.includes('?session_id='), 'Session ID must not be in query parameters')
    assert.equal(capturedHeaders?.['X-Session-ID'], 'session-xyz')
    assert.equal(res.config.provider, 'ollama')
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('createAISession - requests cryptographically random session from backend and rejects on failure without fake fallback', async () => {
  const originalFetch = globalThis.fetch

  globalThis.fetch = async (url, options) => {
    assert.match(url, /\/config\/session$/)
    assert.equal(options.method, 'POST')
    return {
      ok: true,
      status: 200,
      json: async () => ({
        session_id: 'a1b2c3d4e5f60718293a4b5c6d7e8f90',
      }),
    }
  }

  try {
    const sessionId = await createAISession()
    assert.equal(sessionId, 'a1b2c3d4e5f60718293a4b5c6d7e8f90')

    // Backend error must throw instead of generating a fake client-side token
    globalThis.fetch = async () => ({
      ok: false,
      status: 429,
      json: async () => ({ detail: 'Too many session creation requests.' }),
    })
    await assert.rejects(
      () => createAISession(),
      (err) => err.status === 429 && /Too many session creation requests/.test(err.message)
    )

    // Network failure must throw instead of generating a fake client-side token
    globalThis.fetch = async () => {
      throw new TypeError('Failed to fetch')
    }
    await assert.rejects(
      () => createAISession(),
      /Backend Unavailable/
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('inspectDataset - sends X-Session-ID header and rejects missing session', async () => {
  const originalFetch = globalThis.fetch
  const file = new File(['City,Sales\nDelhi,500\n'], 'sales.csv', { type: 'text/csv' })
  let captured = null

  globalThis.fetch = async (url, options) => {
    captured = { url, options }
    return {
      ok: true,
      status: 200,
      json: async () => ({ rows: 1, columns: 2, column_names: ['City', 'Sales'] }),
    }
  }

  try {
    // Missing sessionId must fail loudly before making an anonymous request
    await assert.rejects(
      () => inspectDataset(file),
      /session token is required/i
    )
    assert.equal(captured, null)

    // Valid sessionId is transmitted via X-Session-ID header
    const report = await inspectDataset(file, { sessionId: 'sess-inspect-123456' })
    assert.equal(report.rows, 1)
    assert.match(captured.url, /\/inspect$/)
    assert.equal(captured.options.method, 'POST')
    assert.equal(captured.options.headers['X-Session-ID'], 'sess-inspect-123456')
    assert.ok(captured.options.body instanceof FormData)

    // Backend 401 is surfaced cleanly
    globalThis.fetch = async () => ({
      ok: false,
      status: 401,
      json: async () => ({ detail: 'Invalid or expired session token.' }),
    })
    await assert.rejects(
      () => inspectDataset(file, { sessionId: 'expired-token-123456' }),
      (err) => err.status === 401 && /Invalid or expired session token/.test(err.message)
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('clearAndRenewAISession - clears old session, renews server token, and subsequent calls use renewed token', async () => {
  const originalFetch = globalThis.fetch
  const calls = []

  globalThis.fetch = async (url, options = {}) => {
    calls.push({ url, method: options.method, headers: options.headers || {} })
    if (url.endsWith('/config/clear')) {
      return { ok: true, status: 200, json: async () => ({ success: true, cleared: true }) }
    }
    if (url.endsWith('/config/session')) {
      return { ok: true, status: 200, json: async () => ({ session_id: 'renewed-token-99999999' }) }
    }
    if (url.endsWith('/inspect')) {
      return { ok: true, status: 200, json: async () => ({ rows: 1, columns: 1 }) }
    }
    if (url.endsWith('/clean')) {
      return { ok: true, status: 200, json: async () => ({ cleaned_rows: 1 }) }
    }
    if (url.endsWith('/analyze')) {
      return { ok: true, status: 200, json: async () => ({ summary: 'ok', conversation_id: 'conv-1' }) }
    }
    throw new Error(`Unexpected URL: ${url}`)
  }

  try {
    const result = await clearAndRenewAISession('old-token-11111111')
    assert.equal(result.renewError, null)
    assert.equal(result.sessionId, 'renewed-token-99999999')
    assert.equal(calls[0].url.endsWith('/config/clear'), true)
    assert.equal(calls[0].headers['X-Session-ID'], 'old-token-11111111')
    assert.equal(calls[1].url.endsWith('/config/session'), true)

    const csvFile = new File(['a\n1\n'], 'data.csv', { type: 'text/csv' })
    await inspectDataset(csvFile, { sessionId: result.sessionId })
    await cleanDataset(csvFile, { sessionId: result.sessionId })
    await analyzeDataset({ question: 'Summary', file: csvFile, sessionId: result.sessionId })

    assert.equal(calls[2].headers['X-Session-ID'], 'renewed-token-99999999')
    assert.equal(calls[3].headers['X-Session-ID'], 'renewed-token-99999999')
    assert.equal(calls[4].headers['X-Session-ID'], 'renewed-token-99999999')
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('clearAndRenewAISession - reports renewal failure cleanly without generating a fake token', async () => {
  const result = await clearAndRenewAISession('old-token-22222222', {
    clearFn: async (sid) => {
      assert.equal(sid, 'old-token-22222222')
    },
    createFn: async () => {
      throw new Error('Backend Unavailable')
    },
  })
  assert.equal(result.sessionId, null)
  assert.ok(result.renewError instanceof Error)
  assert.match(result.renewError.message, /Backend Unavailable/)

  // If clearing itself fails, reject before attempting to create a replacement session
  let createCalled = false
  await assert.rejects(
    () =>
      clearAndRenewAISession('old-token-33333333', {
        clearFn: async () => {
          throw new Error('Clear failed')
        },
        createFn: async () => {
          createCalled = true
          return 'should-not-happen'
        },
      }),
    /Clear failed/
  )
  assert.equal(createCalled, false)
})

test('ensureServerSession - creates once when null, propagates via callback, and reuses across clean/download/test', async () => {
  const originalFetch = globalThis.fetch
  let sessionCreations = 0
  let appSessionId = null
  const onSessionIdChange = (id) => {
    appSessionId = id
  }
  const seenHeaders = []

  globalThis.fetch = async (url, options = {}) => {
    seenHeaders.push({ url, sessionHeader: options.headers?.['X-Session-ID'] || null })
    if (url.endsWith('/config/session')) {
      sessionCreations += 1
      return { ok: true, status: 200, json: async () => ({ session_id: 'shared-server-session-01' }) }
    }
    if (url.endsWith('/clean')) {
      return { ok: true, status: 200, json: async () => ({ download_id: 'dl-123', download_filename: 'out.csv' }) }
    }
    if (url.includes('/clean/download/')) {
      return {
        ok: true,
        status: 200,
        headers: { get: () => 'attachment; filename="out.csv"' },
        blob: async () => new Blob(['a\n1\n'], { type: 'text/csv' }),
      }
    }
    if (url.endsWith('/config/test')) {
      return { ok: true, status: 200, json: async () => ({ success: true, message: 'OK' }) }
    }
    throw new Error(`Unexpected URL: ${url}`)
  }

  try {
    const csvFile = new File(['a\n1\n'], 'data.csv', { type: 'text/csv' })

    // 1. First operation (clean) when appSessionId is null creates and propagates session
    const s1 = await ensureServerSession(appSessionId, onSessionIdChange)
    await cleanDataset(csvFile, { sessionId: s1 })
    assert.equal(appSessionId, 'shared-server-session-01')
    assert.equal(sessionCreations, 1)

    // 2. Subsequent operations (download, test connection, repeat clean) reuse exact same session
    const s2 = await ensureServerSession(appSessionId, onSessionIdChange)
    await downloadCleanedDataset('dl-123', 'out.csv', { sessionId: s2 })

    const s3 = await ensureServerSession(appSessionId, onSessionIdChange)
    await testAIProviderConnection({ sessionId: s3, provider: 'ollama', model: 'qwen2.5:1.5b' })

    assert.equal(s1, 'shared-server-session-01')
    assert.equal(s2, 'shared-server-session-01')
    assert.equal(s3, 'shared-server-session-01')
    assert.equal(sessionCreations, 1)

    assert.equal(seenHeaders[1].sessionHeader, 'shared-server-session-01')
    assert.equal(seenHeaders[2].sessionHeader, 'shared-server-session-01')
    assert.equal(seenHeaders[3].sessionHeader, 'shared-server-session-01')
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('ensureServerSession - surfaces session creation failures without updating state or faking a token', async () => {
  let callbackCalled = false
  await assert.rejects(
    () =>
      ensureServerSession(
        null,
        () => {
          callbackCalled = true
        },
        {
          createFn: async () => {
            throw new Error('Backend Unavailable')
          },
        }
      ),
    /Backend Unavailable/
  )
  assert.equal(callbackCalled, false)

  await assert.rejects(
    () =>
      ensureServerSession(
        null,
        () => {
          callbackCalled = true
        },
        {
          createFn: async () => null,
        }
      ),
    /authoritative server session/i
  )
  assert.equal(callbackCalled, false)
})

test('ensureServerSession - concurrent calls share one in-flight request, notify once per listener, and allow retry after failure', async () => {
  let createCalls = 0
  let resolveCreate = null
  const updatedValues = []
  const sharedSetter = (id) => updatedValues.push(id)

  const slowCreate = () => {
    createCalls += 1
    return new Promise((resolve) => {
      resolveCreate = resolve
    })
  }

  const distinctUpdates = []
  const p1 = ensureServerSession(null, sharedSetter, { createFn: slowCreate })
  const p2 = ensureServerSession(null, sharedSetter, { createFn: slowCreate })
  const p3 = ensureServerSession(null, (id) => distinctUpdates.push(id), { createFn: slowCreate })

  assert.equal(createCalls, 1)
  resolveCreate('concurrent-session-abc')

  const [s1, s2, s3] = await Promise.all([p1, p2, p3])
  assert.equal(s1, 'concurrent-session-abc')
  assert.equal(s2, 'concurrent-session-abc')
  assert.equal(s3, 'concurrent-session-abc')
  // Shared setter deduplicated and invoked exactly once; distinct listener also receives the same ID
  assert.deepEqual(updatedValues, ['concurrent-session-abc'])
  assert.deepEqual(distinctUpdates, ['concurrent-session-abc'])

  // Existing session is reused without calling createFn again
  const reused = await ensureServerSession('existing-session-xyz', sharedSetter, {
    createFn: () => {
      throw new Error('Should not create when session exists')
    },
  })
  assert.equal(reused, 'existing-session-xyz')

  // Concurrent failure rejects all waiters without calling listener, and clears in-flight state for retry
  let failAttempts = 0
  let rejectFirst = null
  const failThenSucceed = () => {
    failAttempts += 1
    if (failAttempts === 1) {
      return new Promise((_, reject) => {
        rejectFirst = reject
      })
    }
    return Promise.resolve('retried-session-123')
  }

  const failedUpdates = []
  const fp1 = ensureServerSession(null, (id) => failedUpdates.push(id), { createFn: failThenSucceed })
  const fp2 = ensureServerSession(null, (id) => failedUpdates.push(id), { createFn: failThenSucceed })
  assert.equal(failAttempts, 1)
  rejectFirst(new Error('Network down'))

  await assert.rejects(() => fp1, /Network down/)
  await assert.rejects(() => fp2, /Network down/)
  assert.deepEqual(failedUpdates, [])

  // Independent retry after failure succeeds cleanly with a fresh request
  const retriedUpdates = []
  const retried = await ensureServerSession(null, (id) => retriedUpdates.push(id), {
    createFn: failThenSucceed,
  })
  assert.equal(failAttempts, 2)
  assert.equal(retried, 'retried-session-123')
  assert.deepEqual(retriedUpdates, ['retried-session-123'])
})

test('ensureServerSession - mount/remount guard skips state update after unmount while reusing in-flight request', async () => {
  let createCalls = 0
  let resolveMount = null
  const createOnce = () => {
    createCalls += 1
    return new Promise((resolve) => {
      resolveMount = resolve
    })
  }

  let firstMounted = true
  let secondMounted = true
  const stateUpdates = []

  const pMount1 = ensureServerSession(
    null,
    (id) => {
      if (firstMounted && id) stateUpdates.push(`mount1:${id}`)
    },
    { createFn: createOnce }
  )

  // Simulate React StrictMode unmount followed by remount while request is in flight
  firstMounted = false
  const pMount2 = ensureServerSession(
    null,
    (id) => {
      if (secondMounted && id) stateUpdates.push(`mount2:${id}`)
    },
    { createFn: createOnce }
  )

  assert.equal(createCalls, 1)
  resolveMount('strictmode-session-777')
  const [r1, r2] = await Promise.all([pMount1, pMount2])

  assert.equal(r1, 'strictmode-session-777')
  assert.equal(r2, 'strictmode-session-777')
  assert.deepEqual(stateUpdates, ['mount2:strictmode-session-777'])
})

test('ensureServerSession + inspectDataset - upload reuses App in-flight session without creating a second token', async () => {
  const originalFetch = globalThis.fetch
  let sessionRequests = 0
  let inspectSessionHeader = null
  let resolveSessionFetch = null
  let appSessionId = null

  globalThis.fetch = async (url, options = {}) => {
    if (url.endsWith('/config/session')) {
      sessionRequests += 1
      return new Promise((resolve) => {
        resolveSessionFetch = () =>
          resolve({
            ok: true,
            status: 200,
            json: async () => ({ session_id: 'shared-mount-upload-token' }),
          })
      })
    }
    if (url.endsWith('/inspect')) {
      inspectSessionHeader = options.headers?.['X-Session-ID'] || null
      return {
        ok: true,
        status: 200,
        json: async () => ({ rows: 2, columns: 1, column_names: ['a'] }),
      }
    }
    throw new Error(`Unexpected URL: ${url}`)
  }

  try {
    const appMountPromise = ensureServerSession(null, (id) => {
      appSessionId = id
    })
    const uploadSessionPromise = ensureServerSession(null, (id) => {
      appSessionId = id
    })

    assert.equal(sessionRequests, 1)
    resolveSessionFetch()

    const [mountId, uploadId] = await Promise.all([appMountPromise, uploadSessionPromise])
    assert.equal(mountId, 'shared-mount-upload-token')
    assert.equal(uploadId, 'shared-mount-upload-token')
    assert.equal(appSessionId, 'shared-mount-upload-token')

    const csvFile = new File(['a\n1\n2\n'], 'upload.csv', { type: 'text/csv' })
    const report = await inspectDataset(csvFile, { sessionId: uploadId })
    assert.equal(report.rows, 2)
    assert.equal(inspectSessionHeader, 'shared-mount-upload-token')
    assert.equal(sessionRequests, 1)
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('clearAndRenewAISession + ensureServerSession - deduplicates concurrent creation and reset in both orders', async () => {
  // Direction A: ensureServerSession starts first, clearAndRenewAISession runs concurrently
  let createCallsA = 0
  let resolveA = null
  const updatesA = []
  const createA = () => {
    createCallsA += 1
    return new Promise((resolve) => {
      resolveA = resolve
    })
  }

  const pEnsureA = ensureServerSession(null, (id) => updatesA.push(id), { createFn: createA })
  const pResetA = clearAndRenewAISession('old-session-a', {
    clearFn: async () => {},
    createFn: createA,
  })
  // Allow clearFn microtask to reach ensureServerSession
  await Promise.resolve()
  assert.equal(createCallsA, 1)
  resolveA('shared-reset-token-A')

  const [ensuredA, resetResultA] = await Promise.all([pEnsureA, pResetA])
  assert.equal(ensuredA, 'shared-reset-token-A')
  assert.equal(resetResultA.renewError, null)
  assert.equal(resetResultA.sessionId, 'shared-reset-token-A')
  assert.deepEqual(updatesA, ['shared-reset-token-A'])

  // Direction B: clearAndRenewAISession starts renewal first, ensureServerSession joins it
  let createCallsB = 0
  let resolveB = null
  const updatesB = []
  const createB = () => {
    createCallsB += 1
    return new Promise((resolve) => {
      resolveB = resolve
    })
  }

  const pResetB = clearAndRenewAISession('old-session-b', {
    clearFn: async () => {},
    createFn: createB,
  })
  await Promise.resolve()
  const pEnsureB = ensureServerSession(null, (id) => updatesB.push(id), { createFn: createB })
  assert.equal(createCallsB, 1)
  resolveB('shared-reset-token-B')

  const [resetResultB, ensuredB] = await Promise.all([pResetB, pEnsureB])
  assert.equal(resetResultB.renewError, null)
  assert.equal(resetResultB.sessionId, 'shared-reset-token-B')
  assert.equal(ensuredB, 'shared-reset-token-B')
  assert.deepEqual(updatesB, ['shared-reset-token-B'])

  // Direction C: renewal failure rejects concurrent waiter, notifies no listener, allows retry
  let failOnce = 0
  let rejectC = null
  const updatesC = []
  const createC = () => {
    failOnce += 1
    if (failOnce === 1) {
      return new Promise((_, reject) => {
        rejectC = reject
      })
    }
    return Promise.resolve('recovered-token-C')
  }

  const pResetC = clearAndRenewAISession('old-session-c', {
    clearFn: async () => {},
    createFn: createC,
  })
  await Promise.resolve()
  const pEnsureC = ensureServerSession(null, (id) => updatesC.push(id), { createFn: createC })
  rejectC(new Error('Renewal unavailable'))

  const resetResultC = await pResetC
  assert.equal(resetResultC.sessionId, null)
  assert.match(resetResultC.renewError.message, /Renewal unavailable/)
  await assert.rejects(() => pEnsureC, /Renewal unavailable/)
  assert.deepEqual(updatesC, [])

  const recovered = await ensureServerSession(null, (id) => updatesC.push(id), { createFn: createC })
  assert.equal(recovered, 'recovered-token-C')
  assert.deepEqual(updatesC, ['recovered-token-C'])
})
