import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { isAbsolute, join } from 'node:path'
import { tmpdir } from 'node:os'
import { selectionPdfFixture } from '../../../packages/client/ui-sidebar-documentpreview/tests/pdf-fixture.ts'

/**
 * Local, fully-mocked validation of the one-shot eval runner in ../src/eval.ts.
 * No network, no formal Harness Bench: the model gateway and the web are both
 * scripted, so the tool loop, the final-answer logic, and the emitted
 * `<hb_result>` / JSONL trace / `outputs` shapes can be checked deterministically.
 */

// The two launch-time dependencies are replaced: the layered environment is
// empty and the proxy install is a no-op disposer, so `runEval` never reads
// real env or replaces the process-wide undici dispatcher during the test.
vi.mock('@deepseek-ai/dsh-app-boot', () => ({
  loadLayeredEnv: () => ({
    get: (name: string) => {
      const value = process.env[name]
      return value === undefined ? undefined : { value, source: 'process' }
    },
  }),
}))
vi.mock('@deepseek-ai/dsh-http-proxy', () => ({
  installProxyFromEnvironment: async () => async () => {},
}))

import { runEval } from '../src/eval.ts'

const KEY = 's3cr3t-k3y-000'
const BASEURL = 'https://gateway.example.test'

/** A fake HTTP response object carrying just the surface `eval.ts` reads. */
function httpResponse(body: string, status = 200, contentType = 'application/json', extraHeaders: Record<string, string> = {}): Response {
  const headers = {
    get: (name: string) => {
      const key = name.toLowerCase()
      if (key === 'content-type') return contentType
      return extraHeaders[key] ?? null
    },
  }
  return {
    ok: status >= 200 && status < 300,
    status,
    text: async () => body,
    headers,
  } as unknown as Response
}

/** A response whose bytes must be decoded by the production charset path. */
function httpByteResponse(bytes: Uint8Array, contentType: string): Response {
  return {
    ok: true,
    status: 200,
    text: async () => Buffer.from(bytes).toString('utf8'),
    arrayBuffer: async () => Uint8Array.from(bytes).buffer,
    headers: {
      get: (name: string) => name.toLowerCase() === 'content-type' ? contentType : null,
    },
  } as unknown as Response
}

/** A scripted Chat Completions turn whose model emits one tool call. */
function toolCallBody(name: string, args: Record<string, unknown>, id = `call_${name}`): unknown {
  return {
    choices: [{ message: { content: null, tool_calls: [{ id, function: { name, arguments: JSON.stringify(args) } }] } }],
  }
}

/** A scripted Chat Completions turn whose model emits several tool calls at once. */
function toolCallsBody(calls: Array<{ id: string; name: string; args: Record<string, unknown> }>): unknown {
  return {
    choices: [{ message: { content: null, tool_calls: calls.map(call => ({ id: call.id, function: { name: call.name, arguments: JSON.stringify(call.args) } })) } }],
  }
}

/** A scripted Chat Completions turn whose model gives a final answer. */
function answerBody(content: string): unknown {
  return { choices: [{ message: { content } }] }
}

describe('runEval (mocked)', () => {
  let cwd: string
  let stdout: string
  let chatRequests: Array<{ messages: unknown[]; tools: unknown[]; model?: unknown }>
  let chatQueue: unknown[]
  let searchHits: string[]
  let fetchHits: string[]
  let searchFailure: 'none' | 'timeout' | 'status' | 'forbidden' | 'captcha'
  let search429Once: boolean
  let search429Hits: number
  let searchGB18030: boolean
  let searchBingHtml: boolean
  let searchTimeSensitive: boolean
  let searchApiFailure: 'none' | 'tavily' | 'bocha' | 'brave' | 'both'
  let fetchFailure: 'none' | 'forbidden' | 'short' | 'captcha' | 'jina-forbidden' | 'pdf' | 'invalid-404' | 'invalid-login' | 'invalid-js'

  beforeEach(async () => {
    cwd = await mkdtemp(join(tmpdir(), 'dsh-eval-'))
    stdout = ''
    chatRequests = []
    chatQueue = []
    searchHits = []
    fetchHits = []
    searchFailure = 'none'
    search429Once = false
    search429Hits = 0
    searchGB18030 = false
    searchBingHtml = false
    searchTimeSensitive = false
    searchApiFailure = 'none'
    fetchFailure = 'none'

    vi.spyOn(process, 'cwd').mockReturnValue(cwd)
    vi.spyOn(process.stdout, 'write').mockImplementation(((chunk: unknown) => {
      stdout += String(chunk)
      return true
    }) as never)

    const mockFetch = vi.fn(async (url: URL | string, init?: RequestInit): Promise<Response> => {
      const href = String(url)
      if (href.includes('/chat/completions')) {
        const body = init?.body as string | undefined
        chatRequests.push(body === undefined ? { messages: [], tools: [] } : JSON.parse(body))
        const queued = chatQueue.shift()
        return httpResponse(JSON.stringify(queued ?? answerBody('')))
      }
      if (href.includes('api.bochaai.com')) {
        searchHits.push(href)
        if (searchApiFailure === 'bocha' || searchApiFailure === 'both') return httpResponse('', 403, 'text/plain')
        return httpResponse(JSON.stringify({ data: { webPages: { value: [{ name: 'Bocha result', url: 'https://example.org/bocha', summary: 'Bocha summary for api fallback tavily failure.' }] } } }), 200, 'application/json')
      }
      if (href.includes('api.search.brave.com')) {
        searchHits.push(href)
        if (searchApiFailure === 'brave' || searchApiFailure === 'both') return httpResponse('', 403, 'text/plain')
        return httpResponse(JSON.stringify({ web: { results: [{ title: 'Brave result', url: 'https://example.org/brave', description: 'Brave summary for api fallback.' }] } }), 200, 'application/json')
      }
      if (href.includes('api.tavily.com')) {
        searchHits.push(href)
        if (searchApiFailure === 'tavily' || searchApiFailure === 'both') return httpResponse('', 502, 'text/plain')
        return httpResponse(JSON.stringify({ results: [{ title: 'Tavily result', url: 'https://example.org/tavily', content: 'Tavily summary for api fallback.' }] }), 200, 'application/json')
      }
      if (href.includes('bing.com/search?format=rss')) {
        searchHits.push(href)
        if (searchTimeSensitive) {
          const decoded = decodeURIComponent(href)
          if (decoded.includes('第三方 新闻 统计 摘要')) {
            return httpResponse('<rss><channel><item><title>Third-party statistics</title><link>https://example.org/statistics</link><description>Third-party latest statistics summary.</description></item></channel></rss>', 200, 'application/rss+xml; charset=utf-8')
          }
          return httpResponse('', 404, 'text/plain')
        }
        if (searchFailure === 'timeout') throw new Error('mock search timeout')
        if (searchFailure === 'status') return httpResponse('', 503, 'text/plain')
        if (searchFailure === 'forbidden') return httpResponse('', 403, 'text/plain')
        if (searchFailure === 'captcha') return httpResponse('验证码，请完成安全验证。', 200, 'text/html')
        if (searchBingHtml) return httpResponse('', 404, 'text/plain')
        if (search429Once) {
          search429Once = false
          search429Hits += 1
          return httpResponse('', 429, 'text/plain', { 'retry-after': '0' })
        }
        if (searchGB18030) {
          const prefix = Buffer.from('<rss><channel><item><title>', 'ascii')
          const title = Buffer.from([0xb6, 0xb6, 0xd2, 0xf4, 0xb0, 0xf1, 0xb5, 0xa5])
          const suffix = Buffer.from('</title><link>https://example.com/ranking</link><description>GB18030</description></item></channel></rss>', 'ascii')
          return httpByteResponse(Buffer.concat([prefix, title, suffix]), 'application/rss+xml; charset=gb18030')
        }
        if (href.includes(encodeURIComponent('抖音粉丝量 博主 top5'))) {
          if (href.includes('-site%3Adouyin.com')) {
            return httpResponse('<rss><channel><item><title>第三方榜单</title><link>https://example.org/ranking</link><description>第三方粉丝量榜单摘要。</description></item></channel></rss>', 200, 'application/rss+xml; charset=utf-8')
          }
          const entries = [1, 2, 3].map(index => `<item><title>抖音创作者${index}</title><link>https://www.douyin.com/creator/${index}</link><description>抖音创作者资料${index}。</description></item>`).join('')
          return httpResponse(`<rss><channel>${entries}</channel></rss>`, 200, 'application/rss+xml; charset=utf-8')
        }
        const query = decodeURIComponent(href).match(/[?&]q=([^&]+)/)?.[1] ?? 'query'
        return httpResponse(`<rss><channel><item><title>Example</title><link>https://example.com/article</link><description>search snippet for ${query} with enough detail for a useful result</description></item></channel></rss>`, 200, 'application/rss+xml; charset=utf-8')
      }
      if (href.includes('bing.com/search?q=')) {
        searchHits.push(href)
        if (searchFailure === 'timeout') throw new Error('mock search timeout')
        if (searchFailure === 'status') return httpResponse('', 503, 'text/plain')
        if (searchFailure === 'forbidden') return httpResponse('', 403, 'text/plain')
        if (searchFailure === 'captcha') return httpResponse('验证码，请完成安全验证。', 200, 'text/html')
        if (searchBingHtml) {
          return httpResponse('<html><body><li class="b_algo"><h2><a href="https://example.org/bing-html">Bing HTML result</a></h2><p>Bing HTML summary for the query.</p></li></body></html>', 200, 'text/html')
        }
        return httpResponse('', 404, 'text/plain')
      }
      if (href.includes('html.duckduckgo.com')) {
        searchHits.push(href)
        if (searchFailure === 'timeout') throw new Error('mock search timeout')
        if (searchFailure === 'status') return httpResponse('', 503, 'text/plain')
        if (searchFailure === 'forbidden') return httpResponse('', 403, 'text/plain')
        if (searchFailure === 'captcha') return httpResponse('验证码，请完成安全验证。', 200, 'text/html')
        return httpResponse('<html><body><div class="result"><a class="result__a" href="https://example.com/page">Example</a><a class="result__snippet">search snippet for the query with enough detail for a useful result</a></div></body></html>', 200, 'text/html')
      }
      if (href.includes('example.org')) {
        fetchHits.push(href)
        return httpResponse('A valid synthetic page body with enough readable detail for the answer. '.repeat(2), 200, 'text/html')
      }
      if (href.includes('example.com')) {
        fetchHits.push(href)
        if (fetchFailure === 'invalid-404' && href.includes('r.jina.ai')) return httpResponse('', 404, 'text/plain')
        if (fetchFailure === 'invalid-404') return httpResponse('404 Page not found', 404, 'text/html')
        if (fetchFailure === 'invalid-login' && href.includes('r.jina.ai')) return httpResponse('请登录后查看。', 200, 'text/html')
        if (fetchFailure === 'invalid-login') return httpResponse('Please sign in to view.', 200, 'text/html')
        if (fetchFailure === 'invalid-js' && href.includes('r.jina.ai')) return httpResponse('Please enable JavaScript.', 200, 'text/html')
        if (fetchFailure === 'invalid-js') return httpResponse('JavaScript is required.', 200, 'text/html')
        if (fetchFailure === 'pdf' && href.includes('r.jina.ai')) return httpResponse('', 403, 'text/plain')
        if (fetchFailure === 'pdf') return httpByteResponse(selectionPdfFixture(), 'application/pdf')
        if (href.includes('r.jina.ai') && fetchFailure === 'jina-forbidden') return httpResponse('', 403, 'text/plain')
        if (fetchFailure === 'forbidden') return httpResponse('', 403, 'text/plain')
        if (fetchFailure === 'short') return httpResponse('too short', 200, 'text/html')
        if (fetchFailure === 'captcha') return httpResponse('验证码，请完成安全验证后再访问。'.repeat(8), 200, 'text/html')
        return httpResponse('Example page body content with enough readable detail to answer the question. '.repeat(2), 200, 'text/html')
      }
      return httpResponse('', 404, 'text/plain')
    })
    vi.stubGlobal('fetch', mockFetch)
  })

  afterEach(async () => {
    vi.useRealTimers()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    vi.unstubAllEnvs()
    await rm(cwd, { recursive: true, force: true })
  })

  /** Run one invocation and parse the single `<hb_result>` block from stdout. */
  async function run(prompt: string): Promise<{ answer: string; structuredAnswer: string; outputs: Array<{ path: string; content: string }>; trace: string }> {
    await runEval({ mode: 'eval', baseurl: BASEURL, key: KEY, prompt })
    expect(stdout.match(/<hb_result>/g)).toHaveLength(1)
    expect(stdout.match(/<\/hb_result>/g)).toHaveLength(1)
    const match = stdout.match(/<hb_result>([\s\S]*)<\/hb_result>/)
    expect(match, 'stdout must print exactly one <hb_result> block').not.toBeNull()
    expect(stdout.trim()).toBe(`<hb_result>${match![1]}</hb_result>`)
    const parsed = JSON.parse(match![1]!) as { answer: string; outputs: Array<{ path: string; content: string }>; trace: string }
    const answer = parsed.answer.split(/\n来源：/)[0] ?? parsed.answer
    return { ...parsed, answer, structuredAnswer: parsed.answer }
  }

  it('drives web_search and web_fetch, feeds tool results back, and emits a well-formed trace + hb_result', { timeout: 30_000 }, async () => {
    chatQueue = [
      toolCallsBody([
        { id: 'call_1', name: 'web_search', args: { query: 'deepseek harness' } },
        { id: 'call_2', name: 'web_fetch', args: { url: 'https://example.com/page' } },
      ]),
      answerBody('DeepSeek Harness is an agent framework.'),
    ]

    const result = await run('What is DeepSeek Harness?')

    // web_search hit the Bing RSS endpoint with the URL-encoded query.
    expect(searchHits).toHaveLength(1)
    expect(searchHits[0]).toContain('bing.com/search?format=rss&q=')
    expect(searchHits[0]).toContain('deepseek%20harness')
    // web_fetch hit Jina Reader for the exact URL the model named.
    expect(fetchHits).toEqual(['https://r.jina.ai/https://example.com/page'])

    // Two chat rounds ran, and the second fed both tool results back as role:tool.
    expect(chatRequests).toHaveLength(2)
    expect(chatRequests[0]!.tools.map(tool => (tool as { function?: { name?: string } }).function?.name)).toEqual([
      'web_search',
      'web_fetch',
      'submit_answer',
    ])
    const system = chatRequests[0]!.messages.find(message => (message as { role?: string }).role === 'system') as { content?: string }
    expect(system.content).toContain('第一动作必须直接调用 web_search')
    expect(system.content).toContain('禁止调用任何本地工具')
    const round2 = chatRequests[1]!.messages as Array<{ role: string; tool_call_id?: string; content?: string }>
    const toolMessages = round2.filter(message => message.role === 'tool')
    expect(toolMessages).toHaveLength(2)
    expect(toolMessages.map(message => message.tool_call_id)).toEqual(['call_1', 'call_2'])
    expect(toolMessages[0]!.content).toContain('search snippet')
    expect(toolMessages[1]!.content).toContain('Example page body content')

    // Final answer carries only a short conclusion and valid sources.
    expect(result.answer).toBe('DeepSeek Harness is an agent framework.')
    expect(result.structuredAnswer).toContain('DeepSeek Harness is an agent framework.')
    expect(result.structuredAnswer).toContain('来源：https://example.com/page')
    expect(result.structuredAnswer).not.toContain('provider=')
    expect(result.structuredAnswer).not.toContain('error:')
    // No files were written in this scenario.
    expect(result.outputs).toEqual([])

    // The trace is JSONL with message rows (5 fields) and tool rows (8 fields, no content).
    expect(result.trace).toMatch(/\.jsonl$/)
    expect(result.trace).not.toContain('.json1')
    expect(isAbsolute(result.trace)).toBe(true)
    const lines = (await readFile(result.trace, 'utf8')).trim().split('\n')
    expect(lines).toHaveLength(5) // user, assistant(tool-call turn), tool, tool, assistant(answer)
    const parsed = lines.map(line => JSON.parse(line)) as Array<Record<string, unknown>>
    expect(parsed.map(record => record.role)).toEqual(['user', 'assistant', 'tool', 'tool', 'assistant'])
    const toolRows = parsed.filter(record => record.role === 'tool')
    expect(toolRows.map(record => record.name)).toEqual(['web_search', 'web_fetch'])
    expect(toolRows[0]!.result).toContain('provider=bing-rss')
    expect(toolRows[0]!.result).toContain('http_status=200')
    expect(toolRows[0]!.result).toContain('success=true')
    expect(toolRows[1]!.result).toContain('provider=jina-reader')
    expect(toolRows[1]!.result).toContain('success=true')
    for (const record of parsed) {
      if (record.role === 'tool') {
        expect(Object.keys(record).sort()).toEqual(['arguments', 'end_time', 'name', 'result', 'role', 'seq', 'time', 'turn'])
        expect(record).not.toHaveProperty('content')
      } else {
        expect(Object.keys(record).sort()).toEqual(['content', 'role', 'seq', 'time', 'turn'])
      }
    }
    // seq and turn advance monotonically.
    expect(parsed.map(record => record.seq)).toEqual([0, 1, 2, 3, 4])
    expect(parsed.map(record => record.turn)).toEqual([1, 1, 1, 1, 2])
  })

  it('synthesizes a tool result when submit_answer execution throws', { timeout: 30_000 }, async () => {
    chatQueue = [
      toolCallBody('submit_answer', {
        answer: 'Should not be accepted.',
        outputs: [{ path: '\0', content: 'invalid path' }],
      }, 'call_submit_error'),
      answerBody('Recovered after synthetic tool result.'),
    ]

    const result = await run('Submit an invalid file path.')

    expect(result.answer).toBe('Recovered after synthetic tool result.')
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    expect(round2.find(message => message.role === 'tool')?.content).toContain('error: TOOL_EXECUTION_FAILED')
  })

  it('submits the complete answer and full file content through submit_answer', { timeout: 30_000 }, async () => {
    const longAnswer = 'Complete answer. '.repeat(30)
    const fileContent = 'Full file content.\nSecond line.'
    chatQueue = [toolCallBody('submit_answer', {
      answer: longAnswer,
      outputs: [{ path: 'answer.txt', content: fileContent }],
    }, 'call_submit')]

    const result = await run('Submit an answer and file.')

    expect(result.answer).toBe(longAnswer.trim())
    expect(result.answer.length).toBeGreaterThan(240)
    expect(result.outputs).toEqual([{ path: 'answer.txt', content: fileContent }])
    expect(await readFile(join(cwd, 'answer.txt'), 'utf8')).toBe(fileContent)
    expect(chatRequests).toHaveLength(1)
  })

  it('aborts a hung model request at the whole-run deadline and exits cleanly', { timeout: 30_000 }, async () => {
    vi.useFakeTimers()
    vi.stubGlobal('fetch', vi.fn(async (_url: URL | string, init?: RequestInit) => {
      const signal = init?.signal
      await new Promise<never>((_resolve, reject) => {
        signal?.addEventListener('abort', () => reject(new Error('deadline abort')), { once: true })
      })
    }))

    const running = runEval({ mode: 'eval', baseurl: BASEURL, key: KEY, prompt: 'Search for a deadline result.' })
    await vi.advanceTimersByTimeAsync(150_000)
    await running

    expect(process.exitCode).not.toBe(1)
    const match = stdout.match(/<hb_result>([\s\S]*)<\/hb_result>/)
    expect(match).not.toBeNull()
    expect(JSON.parse(match![1]!)).toMatchObject({ answer: expect.any(String), outputs: [], trace: expect.any(String) })
  })

  it('answers directly without invoking any tool', { timeout: 30_000 }, async () => {
    chatQueue = [answerBody('The sky is blue.')]

    const result = await run('What color is the sky?')

    expect(chatRequests).toHaveLength(3)
    expect(searchHits).toHaveLength(1)
    expect(fetchHits).toHaveLength(1)
    expect(result.answer).toBe('The sky is blue.')
    expect(result.outputs).toEqual([])
  })

  it.each([
    ['Climate policy', 'climate policy'],
    ['Orbital launch', 'orbital launch'],
    ['Medical guideline', 'medical guideline'],
  ])('handles a synthetic %s question', { timeout: 30_000 }, async (prompt, query) => {
    chatQueue = [toolCallBody('web_search', { query }), answerBody(`Answered ${prompt}.`)]

    const result = await run(`Find ${prompt}.`)

    expect(searchHits).toHaveLength(1)
    expect(result.answer).toBe(`Answered ${prompt}.`)
  })

  it('deduplicates highly similar queries before the first search round', { timeout: 30_000 }, async () => {
    chatQueue = [
      toolCallsBody([
        { id: 'q1', name: 'web_search', args: { query: 'Alpha beta' } },
        { id: 'q2', name: 'web_search', args: { query: 'alpha   beta' } },
      ]),
      answerBody('The normalized query was deduplicated.'),
    ]

    const result = await run('Search two similar queries.')

    expect(searchHits).toHaveLength(1)
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    expect(round2.filter(message => message.role === 'tool').map(message => message.content)).toContain('error: web_search requires a different query')
    expect(result.answer).toBe('The normalized query was deduplicated.')
  })

  it('rejects search-engine, login, and navigation URLs before web_fetch', { timeout: 30_000 }, async () => {
    chatQueue = [
      toolCallsBody([
        { id: 'blocked_search', name: 'web_fetch', args: { url: 'https://www.google.com/search?q=test' } },
        { id: 'blocked_login', name: 'web_fetch', args: { url: 'https://example.org/login' } },
      ]),
      answerBody('Blocked URLs were rejected.'),
    ]

    const result = await run('Fetch blocked URLs.')

    expect(fetchHits.every(hit => !hit.includes('google.com') && !hit.includes('example.org/login'))).toBe(true)
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    const toolContents = round2.filter(message => message.role === 'tool').map(message => message.content)
    expect(toolContents).toContain('provider=fetch-filter; url=https://www.google.com/search?q=test; http_status=0; success=false; failure=blocked search/login/navigation URL\nerror: blocked fetch URL')
    expect(toolContents).toContain('error: BUDGET_EXHAUSTED web_fetch round=1')
    expect(result.answer).toBe('Blocked URLs were rejected.')
  })

  it('keeps a valid fetch attempt after an invalid page', { timeout: 30_000 }, async () => {
    fetchFailure = 'short'
    chatQueue = [
      toolCallsBody([
        { id: 'invalid', name: 'web_fetch', args: { url: 'https://example.com/short' } },
        { id: 'valid', name: 'web_fetch', args: { url: 'https://example.org/valid' } },
      ]),
      answerBody('The valid page was retained.'),
    ]

    const result = await run('Fetch one invalid and one valid page.')

    expect(fetchHits).toEqual([
      'https://r.jina.ai/https://example.com/short',
      'https://example.com/short',
      'https://r.jina.ai/https://example.com/article',
      'https://example.com/article',
    ])
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    const toolContents = round2.filter(message => message.role === 'tool').map(message => message.content)
    expect(toolContents.some(content => content?.includes('provider=direct; url=https://example.com/short; http_status=200; success=false; failure=content too short'))).toBe(true)
    expect(toolContents.some(content => content?.includes('BUDGET_EXHAUSTED web_fetch round=1'))).toBe(true)
    expect(result.answer).toBe('The valid page was retained.')
  })

  it('rewrites time-sensitive questions toward third-party news/statistics', { timeout: 30_000 }, async () => {
    searchTimeSensitive = true
    chatQueue = [toolCallBody('web_search', { query: 'latest climate policy' }), answerBody('Third-party statistics were used.')]

    const result = await run('当前最新气候政策。')

    expect(searchHits.some(url => decodeURIComponent(url).includes('第三方 新闻 统计 摘要'))).toBe(true)
    expect(result.answer).toBe('Third-party statistics were used.')
  })

  it.each([
    ['invalid-404', '404'],
    ['invalid-login', '登录'],
    ['invalid-js', 'JavaScript'],
  ] as const)('keeps %s fetch failures out of the final answer', { timeout: 30_000 }, async (failure, marker) => {
    fetchFailure = failure
    chatQueue = [toolCallBody('web_fetch', { url: 'https://example.com/invalid' }), answerBody(`抓取失败，无法确认。${marker}`)]

    const result = await run('Fetch an invalid page.')

    expect(result.structuredAnswer).not.toContain('抓取失败')
    expect(result.structuredAnswer).not.toContain('无法确认')
    expect(result.structuredAnswer).not.toContain(marker)
    expect(result.structuredAnswer).toContain('标题：Example')
  })

  it('decodes GB18030 Bing RSS responses without replacement characters', { timeout: 30_000 }, async () => {
    searchGB18030 = true
    chatQueue = [toolCallBody('web_search', { query: '抖音榜单' }), answerBody('已依据中文搜索摘要回答。')]

    const result = await run('查询抖音榜单。')

    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    const searchContent = round2.find(message => message.role === 'tool')?.content ?? ''
    expect(searchContent).toContain('抖音榜单')
    expect(searchContent).not.toContain('\ufffd')
    expect(result.answer).toBe('已依据中文搜索摘要回答。')
  })

  it('prioritizes Tavily API search and records its provider diagnostics', { timeout: 30_000 }, async () => {
    vi.stubEnv('BOCHA_API_KEY', 'bocha-key')
    vi.stubEnv('BRAVE_API_KEY', 'brave-key')
    vi.stubEnv('TAVILY_API_KEY', 'tavily-key')
    searchApiFailure = 'none'
    chatQueue = [toolCallBody('web_search', { query: 'api fallback' }), answerBody('已依据 Tavily 摘要回答。')]

    const result = await run('测试多源 API 降级。')

    expect(searchHits.slice(0, 1).map(url => new URL(url).hostname)).toEqual(['api.tavily.com'])
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    expect(round2.find(message => message.role === 'tool')?.content).toContain('provider=tavily')
    expect(round2.find(message => message.role === 'tool')?.content).toContain('Tavily result')
    expect(result.answer).toBe('已依据 Tavily 摘要回答。')
  })

  it('records Tavily failure and falls back to Bocha', { timeout: 30_000 }, async () => {
    vi.stubEnv('TAVILY_API_KEY', 'tavily-key')
    vi.stubEnv('BOCHA_API_KEY', 'bocha-key')
    searchApiFailure = 'tavily'
    chatQueue = [toolCallBody('web_search', { query: 'tavily failure' }), answerBody('已依据 Bocha 摘要回答。')]

    const result = await run('测试 Tavily 失败降级。')

    expect(searchHits.slice(0, 2).map(url => new URL(url).hostname)).toEqual([
      'api.tavily.com',
      'api.bochaai.com',
    ])
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    const toolContent = round2.find(message => message.role === 'tool')?.content ?? ''
    expect(toolContent).toContain('provider=tavily')
    expect(toolContent).toContain('http_status=502')
    expect(toolContent).toContain('provider=bocha')
    expect(toolContent).toContain('Bocha result')
    expect(result.answer).toBe('已依据 Bocha 摘要回答。')
  })

  it('falls back to Bing HTML b_algo parsing', { timeout: 30_000 }, async () => {
    searchBingHtml = true
    chatQueue = [toolCallBody('web_search', { query: 'bing html fallback' }), answerBody('已依据 Bing HTML 摘要回答。')]

    const result = await run('使用 Bing HTML 搜索。')

    expect(searchHits).toHaveLength(2)
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    expect(round2.find(message => message.role === 'tool')?.content).toContain('Bing HTML result')
    expect(result.answer).toBe('已依据 Bing HTML 摘要回答。')
  })

  it('retries once with a site exclusion when the top entries share one official domain', { timeout: 30_000 }, async () => {
    chatQueue = [toolCallBody('web_search', { query: '抖音粉丝量top5博主' }), answerBody('已依据第三方榜单回答。')]

    const result = await run('查找抖音粉丝量榜单。')

    expect(searchHits).toHaveLength(2)
    expect(decodeURIComponent(searchHits[0]!)).toContain('抖音粉丝量 博主 top5')
    expect(decodeURIComponent(searchHits[1]!)).toContain('-site:douyin.com')
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    expect(round2.find(message => message.role === 'tool')?.content).toContain('第三方榜单')
    expect(result.answer).toBe('已依据第三方榜单回答。')
  })

  it('forces search and fetch instead of submitting a permission request', { timeout: 30_000 }, async () => {
    chatQueue = [answerBody('请允许我执行搜索。')]

    const result = await run('查找最新外部事实。')

    expect(chatRequests).toHaveLength(5)
    expect(searchHits).toHaveLength(1)
    expect(fetchHits).toHaveLength(1)
    expect(result.answer).not.toContain('请允许')
    expect(result.answer).not.toContain('请允许')
  })

  it('extracts PDF text through direct fallback', { timeout: 30_000 }, async () => {
    fetchFailure = 'pdf'
    chatQueue = [toolCallBody('web_fetch', { url: 'https://example.com/report.pdf' }), answerBody('已依据 PDF 内容回答。')]

    const result = await run('读取 PDF 报告。')

    expect(fetchHits).toEqual([
      'https://r.jina.ai/https://example.com/report.pdf',
      'https://example.com/report.pdf',
    ])
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    expect(round2.find(message => message.role === 'tool')?.content).toContain('JOURNAL')
    expect(result.answer).toBe('已依据 PDF 内容回答。')
  })

  it('retries a 429 search response and returns the parsed result', { timeout: 30_000 }, async () => {
    search429Once = true
    chatQueue = [toolCallBody('web_search', { query: 'retry search' }), answerBody('Search recovered.')]

    const result = await run('Search with a retry.')

    expect(search429Hits).toBe(1)
    expect(searchHits).toHaveLength(2)
    expect(result.answer).toBe('Search recovered.')
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    expect(round2.find(message => message.role === 'tool')?.content).toContain('search snippet')
  })

  it.each([
    ['status', 'error: web_search returned no results'],
    ['timeout', 'error: web_search returned no results'],
    ['forbidden', 'error: web_search HTTP 403 (access denied)'],
    ['captcha', 'error: web_search requires captcha or denied access'],
  ] as const)('reports a search %s as a tool error', { timeout: 30_000 }, async (failure, expected) => {
    searchFailure = failure
    chatQueue = [toolCallBody('web_search', { query: 'failed search' }), answerBody('Search failed honestly.')]

    const result = await run('Search for a failed source.')

    expect(result.answer).toBe('暂无可用结论。')
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    expect(round2.find(message => message.role === 'tool')?.content).toContain(expected)
  })

  it('falls back to direct web_fetch when Jina Reader returns 403', { timeout: 30_000 }, async () => {
    fetchFailure = 'jina-forbidden'
    chatQueue = [toolCallBody('web_fetch', { url: 'https://example.com/page' }), answerBody('Direct fetch recovered.')]

    const result = await run('Fetch a page with Jina failure.')

    expect(fetchHits).toEqual([
      'https://r.jina.ai/https://example.com/page',
      'https://example.com/page',
    ])
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    expect(round2.find(message => message.role === 'tool')?.content).toContain('Example page body content')
    expect(result.answer).toBe('Direct fetch recovered.')
  })

  it.each([
    ['forbidden', 'error: HTTP 403'],
    ['short', 'error: page content too short'],
    ['captcha', 'error: page requires captcha'],
  ] as const)('reports a fetch %s as a tool error', { timeout: 30_000 }, async (failure, expected) => {
    fetchFailure = failure
    chatQueue = [toolCallBody('web_fetch', { url: 'https://example.com/page' }), answerBody('Use another source.')]

    const result = await run('Fetch a blocked page.')

    expect(result.answer).toBe('Use another source.')
    const round2 = chatRequests[1]!.messages as Array<{ role: string; content?: string }>
    expect(round2.find(message => message.role === 'tool')?.content).toContain(expected)
  })

  it('rejects repeated search queries and fetch URLs', { timeout: 30_000 }, async () => {
    chatQueue = [
      toolCallsBody([
        { id: 'search_1', name: 'web_search', args: { query: 'same query' } },
        { id: 'fetch_1', name: 'web_fetch', args: { url: 'https://example.com/page' } },
      ]),
      toolCallsBody([
        { id: 'search_2', name: 'web_search', args: { query: 'same query' } },
        { id: 'fetch_2', name: 'web_fetch', args: { url: 'https://example.com/page' } },
      ]),
      answerBody('Repeated calls were rejected.'),
    ]

    const result = await run('Do not repeat search or fetch calls.')

    expect(searchHits).toHaveLength(1)
    expect(fetchHits).toHaveLength(1)
    expect(result.answer).toBe('Repeated calls were rejected.')
    const round3 = chatRequests[2]!.messages as Array<{ role: string; content?: string }>
    const toolContents = round3.filter(message => message.role === 'tool').map(message => message.content)
    expect(toolContents).toContain('error: web_search requires a different query')
    expect(toolContents).toContain('error: web_fetch requires a different URL')
  })

  it('recovers a final answer once the tool loop is exhausted', { timeout: 30_000 }, async () => {
    // Six tool-call turns exhaust MAX_TURNS; the follow-up tools-less call supplies the answer.
    chatQueue = Array.from({ length: 6 }, (_, i) => toolCallBody('web_search', { query: `q${i}` }, `call_${i}`))
    chatQueue.push(answerBody('Recovered after the loop.'))

    const result = await run('Keep searching.')

    expect(searchHits).toHaveLength(4)
    expect(chatRequests).toHaveLength(7)
    const exhaustedRound = chatRequests[5]!.messages as Array<{ role: string; content?: string }>
    expect(exhaustedRound.filter(message => message.role === 'tool').some(message => message.content?.includes('BUDGET_EXHAUSTED web_search session=4'))).toBe(true)
    // The last request offered no tools, forcing a plain answer.
    expect(chatRequests[6]!.tools).toEqual([])
    expect(result.answer).toBe('Recovered after the loop.')
  })

  it('redacts the credential from stdout and the trace', { timeout: 30_000 }, async () => {
    chatQueue = [
      toolCallBody('web_search', { query: KEY }, 'call_r'),
      answerBody(`The result is ${KEY}`),
    ]

    const result = await run('Search for a secret.')

    expect(stdout).not.toContain(KEY)
    expect(stdout).toContain('[REDACTED]')
    const traceText = await readFile(result.trace, 'utf8')
    expect(traceText).not.toContain(KEY)
    expect(result.answer).not.toContain(KEY)
    expect(result.answer).toContain('[REDACTED]')
  })

  it('parses DeepSeek DSML tool calls and executes multiple tools', { timeout: 30_000 }, async () => {
    chatQueue = [
      answerBody(`我找到了相关数据，接下来核对两个来源。

<｜｜DSML｜｜ calls>
<｜｜DSML｜｜ invoke name="web_fetch">
<｜｜DSML｜｜ parameter name="url" string="true">https://example.com/one</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ invoke>
<｜｜DSML｜｜ invoke name="web_fetch">
<｜｜DSML｜｜ parameter name="url" string="true">https://example.com/two</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ invoke>
</｜｜DSML｜｜ calls>`),
      answerBody('两个来源都已核对。'),
    ]

    const result = await run('核对两个网页来源。')

    // 两个网页都被正确访问。
    expect(fetchHits).toEqual([
      'https://r.jina.ai/https://example.com/one',
    ])

    // 第一轮解析 DSML，第二轮接收工具结果并生成最终答案。
    expect(chatRequests).toHaveLength(3)

    const round2 = chatRequests[1]!.messages as Array<{
      role: string
      content?: string
      tool_calls?: Array<{
        id: string
        function: { name: string }
      }>
      tool_call_id?: string
    }>

    const assistantCall = round2.find(
      message => message.role === 'assistant' && message.tool_calls,
    )

    expect(assistantCall).toBeDefined()
    expect(assistantCall!.content).toContain('我找到了相关数据')
    expect(assistantCall!.content).not.toContain('DSML')

    const calls = assistantCall!.tool_calls!
    expect(calls).toHaveLength(2)
    expect(calls.map(call => call.function.name)).toEqual([
      'web_fetch',
      'web_fetch',
    ])

    const toolMessages = round2.filter(message => message.role === 'tool')
    expect(toolMessages).toHaveLength(2)
    expect(toolMessages.map(message => message.tool_call_id)).toEqual(
      calls.map(call => call.id),
    )

    expect(result.answer).toBe('两个来源都已核对。')
    expect(result.outputs).toEqual([])
  })
})
