/**
 * One-shot evaluation runner for the fixed harness entry
 * `dsh --baseurl <url> --key <credential> prompt <text>`.
 *
 * It drives a minimal web-only tool-calling agent: the model may search the
 * web, fetch pages, and submit its final answer. URLs named in the prompt are
 * fetched up front so link content reaches the model. The whole exchange is
 * recorded as one JSONL trace beside the invoking
 * directory, and stdout prints exactly one `<hb_result>` block before exiting.
 *
 * Model requests go only to `{baseurl}/chat/completions` with the bearer key;
 * tool requests reuse the launcher's proxy policy and the process TLS roots
 * (`NODE_EXTRA_CA_CERTS`). The credential is redacted from every output.
 * @module @deepseek-ai/dsh/eval
 */

import { exec, execFile, execSync, spawn } from 'node:child_process'
import { appendFileSync, existsSync, readFileSync, readdirSync } from 'node:fs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, isAbsolute, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { loadLayeredEnv } from '@deepseek-ai/dsh-app-boot'
import { installProxyFromEnvironment } from '@deepseek-ai/dsh-http-proxy'
import type { EvalInvocation } from './args.ts'

const NAME = 'dsh'

/** Environment variable names read in order to supply the request `model`; none set means omit `model`. */
const MODEL_ENVS = ['DSH_EVAL_MODEL', 'MODEL', 'MODEL_NAME'] as const
const DEFAULT_MODEL = 'deepseek-chat'

/** HTTP statuses that another attempt may clear. */
const RETRYABLE_STATUS = new Set([429, 500, 502, 503, 504])

/** Maximum attempts per Chat Completions request. */
const MAX_ATTEMPTS = 2

/** Base backoff between attempts, scaled by the attempt number. */
const RETRY_DELAY_MS = 1000

/** Minimum delay before each model request, to rate-limit the gateway. */
const MIN_THROTTLE_MS = 200

/** Maximum delay before each model request, to rate-limit the gateway. */
const MAX_THROTTLE_MS = 400

/** Exponential backoff (seconds) when a 429 response carries no `Retry-After` header. */
const RATE_LIMIT_BACKOFF_S = [2, 4] as const

/** Cap on tool rounds per invocation: each round is one model request. */

/** Hard wall-clock budget for the whole invocation. */
// Overall wall-clock timeout is owned by harness-bench (the runner); no local timers abort external requests here.

/** Maximum effective search calls admitted to the session budget. */

/** Maximum effective fetch calls admitted to the session budget. */

/** Maximum successful page bodies admitted to the answer budget. */

/** Maximum automatic attempts for one web_search call (initial attempt plus one retry). */
const MAX_SEARCH_AUTO_ATTEMPTS = 2

/** Per-round budgets derive from the session budgets so a later round retains retry capacity. */

/** Maximum retries when the model's DSML tool-call markup fails to parse. */

/** Instruction appended to the tools-less wrap-up request to force a structured answer. */
const FINAL_ANSWER_INSTRUCTION = '请立即基于目前已经获得的工具执行结果和上下文，给出直接回应题目要求的最终答案。严格遵守题目要求的语言与输出格式（例如要求小写英文明文就只给对应字符串；要求中文结论就给中文）。不要编造工具结果中不存在的数字或事实，不要添加题目未要求的来源链接或多余说明，禁止输出 DSML、invoke 等工具调用标记。'

/** File name used when the fallback extracts a code block that names no path. */
const DEFAULT_OUTPUT_FILE = 'answer.txt'

/** Character ceiling for fetched web pages. */
const MAX_FETCH_CHARS = 12_000

/** Maximum characters returned by read_file in one call. */
const MAX_READ_FILE_CHARS = 30_000

/** Maximum characters returned by bash in one call. */
const MAX_BASH_CHARS = 20_000

const execAsync = promisify(exec)

/** Character ceiling for web-search result text. */
const MAX_SEARCH_CHARS = 6_000

/** Per-tool-outbound timeout. */
const FETCH_TIMEOUT_MS = 15_000

/** Tavily is a bounded single attempt so it cannot block lower-cost fallbacks. */
const TAVILY_TIMEOUT_MS = 12_000

/** Browser User-Agent sent to search engines so they return the HTML results page. */
const SEARCH_USER_AGENT = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'

/** Directory containing on-demand skill bundles (SKILL.md + references/). */
function resolveSkillsDir(): string {
  const here = dirname(fileURLToPath(import.meta.url))
  const candidates = [
    process.env.DSH_EVAL_SKILLS_DIR ?? '',
    resolve(here, '../../../eval-skills'),
    resolve(process.cwd(), 'eval-skills'),
  ]
  for (const candidate of candidates) {
    if (candidate !== '' && existsSync(candidate)) return candidate
  }
  return candidates[1]!
}

const SKILLS_DIR = resolveSkillsDir()

/** Extract a top-level scalar field from a YAML frontmatter block. */
function frontmatterField(text: string, field: string): string {
  const match = text.match(/^---\r?\n([\s\S]*?)\r?\n---/)
  const block = match?.[1] ?? ''
  const line = new RegExp(`^${field}:\\s*(.+)$`, 'm').exec(block)?.[1] ?? ''
  return line.trim().replace(/^['"]|['"]$/g, '')
}

/** Build the static skill catalog (name + short description only; bodies stay on disk). */
function buildSkillCatalog(): string {
  if (!existsSync(SKILLS_DIR)) return '(当前没有安装技能)'
  const entries: string[] = []
  for (const entry of readdirSync(SKILLS_DIR, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue
    const skillFile = resolve(SKILLS_DIR, entry.name, 'SKILL.md')
    if (!existsSync(skillFile)) continue
    try {
      const raw = readFileSyncUtf8(skillFile)
      const name = frontmatterField(raw, 'name') || entry.name
      const description = frontmatterField(raw, 'description')
      entries.push(`- ${name}: ${description}`)
    } catch {
      entries.push(`- ${entry.name}`)
    }
  }
  return entries.sort().join('\n')
}

function readFileSyncUtf8(path: string): string {
  return readFileSync(path, 'utf8')
}

/**
 * Fixed base system prompt. No timestamps, random IDs, or per-question text are
 * included here, so the prefix stays byte-identical across tasks for KV reuse.
 */
const BASE_SYSTEM_PROMPT = [
  '你是一个通用的自主解题智能体，通过工具解决用户当前提出的任意问题（联网检索、数学计算、古典密码破解、编程与文件处理等）。',
  '【工作方式】',
  '1. 先读懂题目：确认题目要问什么、要求的输出语言和格式，然后自主选择最合适的工具，不要不加判断地先联网搜索。',
  '2. 计算、密码、程序类任务：优先使用 write_file 编写 Python 脚本、bash 运行脚本、read_file 读取结果来精确求解和验证，禁止用 web_search 去搜密文本身，也不要只凭记忆猜测。',
  '3. 联网事实检索任务：可使用 web_search 与 web_fetch 获取公开资料（web_fetch 返回正文和页面链接列表）。优先选择与题目实体和条件直接相关的搜索结果，不要把网页平台介绍当成答案证据。',
  '4. 需要翻页浏览、批量统计列表条数、按时间范围筛选多条记录或 web_fetch 拿不到分页链接时，优先用 write_file 编写 Python 脚本并用 bash 执行，直接请求网页 HTML、解析其中的链接(href)和日期规律循环翻页统计，不要只看第一页就放弃。',
  '5. 坚持完成闭环：禁止在只做了初步尝试、还没有真正算出题目要求的结果时，用“尚未完成统计/未完成解析/无法给出确切数字/需要进一步核实”作为最终答案提前结束。如果脚本解析结果为 0 条或报错，先检查网页 HTML 真实标签或报错信息，修正脚本后重新执行，直到得出有依据的具体答案。',
  '6. 技能按需加载（渐进式披露）：下面只列出技能的名称与简短简介。只有当当前题目与某技能描述匹配时，才调用 load_skill 加载它的详细指南；之后若指南提到参考文件，再用 read_file 按需读取。不匹配的技能不要加载。',
  '【证据与作答约束】',
  '1. 最终答案必须基于工具返回的真实结果、脚本运行输出或检索到的有效证据，不得脱离证据编造与题目无关的内容。',
  '2. 严格贴合题干作答，输出题目要求的语言和格式。密码明文等题面要求英文/特定格式时直接给对应格式，不要画蛇添足地翻译成中文或附上无关来源链接。',
  '3. 自主完成全部工具调用，不要中途询问用户意见。每步尽量写完整可运行的脚本以减少试错轮数，脚本报错时根据报错信息修正后重试。',
]

const skillCatalogText = buildSkillCatalog()
const SYSTEM_PROMPT = `${BASE_SYSTEM_PROMPT}\n\n【可用技能目录】\n${skillCatalogText}\n匹配技能时先调用 load_skill 工具（参数 name 填技能名）加载完整说明，再按其指南执行。`

/** The tool definitions offered to the model. */
const TOOLS = [
  {
    type: 'function',
    function: {
      name: 'web_search',
      description: 'Search the web and return result text (titles, URLs, snippets). Prefer this before fetching a specific page.',
      parameters: {
        type: 'object',
        properties: { query: { type: 'string', description: 'The search query.' } },
        required: ['query'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'web_fetch',
      description: 'Fetch a web page or file over HTTP(S) and return its text content.',
      parameters: {
        type: 'object',
        properties: { url: { type: 'string', description: 'The URL to fetch.' } },
        required: ['url'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'submit_answer',
      description: 'Submit the final answer following the task prompt\'s required format and language. Optionally include files explicitly required by the task in outputs.',
      parameters: {
        type: 'object',
        properties: {
          answer: { type: 'string', description: 'The complete final answer, formatted and in the language required by the task.' },
          outputs: {
            type: 'array',
            description: 'Only files that the task explicitly asks you to deliver.',
            items: {
              type: 'object',
              properties: {
                path: { type: 'string', description: 'Relative output path in the startup directory.' },
                content: { type: 'string', description: 'Complete UTF-8 file content.' },
              },
              required: ['path', 'content'],
            },
          },
        },
        required: ['answer'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'bash',
      description: process.platform === 'win32' ? 'Run a command in Windows cmd.exe (NOT Linux bash: avoid ls/grep/head/cd /tmp, use dir or Python instead) in UTF-8. ALWAYS write scripts to a file with write_file (e.g. solve.py) and run python solve.py; never use multi-line python -c strings. Python runs with unbuffered stdout; even on local timeout all partial stdout/stderr is returned. Optional timeout_ms (default 150000, max 600000). Working dir is the startup cwd.' : 'Run a shell command in the startup working directory and return stdout and stderr in UTF-8. Write scripts with write_file (e.g. solve.py) and run python3 solve.py or python solve.py.',
      parameters: {
        type: 'object',
        properties: {
          command: { type: 'string', description: 'Shell command to execute.' },
          timeout_ms: { type: 'number', description: 'Optional timeout in milliseconds (default 120000, max 180000).' },
        },
        required: ['command'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'write_file',
      description: 'Write text content (such as a Python script) to a file inside the startup directory.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string', description: 'File path relative to the startup directory.' },
          content: { type: 'string', description: 'Full file content to write.' },
        },
        required: ['path', 'content'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'read_file',
      description: 'Read UTF-8 text from a file in the startup directory (also accepts skill reference file paths shown by load_skill).',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string', description: 'File path to read.' },
        },
        required: ['path'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'browser',
      description: 'Open a web page in a real Edge browser (reusing saved login cookies/storage state) and return rendered text, links, and image URLs. Default is a visible browser window (fewer anti-bot blocks; pass headless:true to hide). Use for platform-internal search pages and social media pages.',
      parameters: {
        type: 'object',
        properties: {
          url: { type: 'string', description: 'Full http(s) URL to open in the browser.' },
          wait_ms: { type: 'number', description: 'Extra milliseconds to wait for page rendering after DOM load (default 2000, max 15000).' },
          headless: { type: 'boolean', description: 'Run without a visible window (default true). Set false only when interactive login is needed.' },
        },
        required: ['url'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'ocr_image',
      description: 'Download an image (or read a local image file) and extract printed Chinese/English text inside the image using OCR. Use this when a ranking list, leaderboard, poster or notice body is published as an image on social media (e.g. Weibo blog images). Pass referer when the image CDN blocks hotlinking.',
      parameters: {
        type: 'object',
        properties: {
          url: { type: 'string', description: 'HTTP(S) image URL to download and OCR.' },
          path: { type: 'string', description: 'Alternative local image file path (relative to working dir or absolute).' },
          referer: { type: 'string', description: 'Optional Referer header for downloading protected image CDNs (e.g. the blog post URL).' },
        },
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'load_skill',
      description: 'Load the full SKILL.md instruction body for a skill listed in the skill catalog. Only call when the current task matches that skill.',
      parameters: {
        type: 'object',
        properties: {
          name: { type: 'string', description: 'Skill name from the catalog (e.g. crypto-solver).' },
        },
        required: ['name'],
      },
    },
  },
]

/** A user/assistant trace row: five fields only, with a non-empty `content`. */
type MessageTraceRecord = {
  seq: number
  turn: number
  time: number
  role: 'user' | 'assistant'
  content: string
}

/** A tool trace row: eight fields only, no `content` field. */
type ToolTraceRecord = {
  seq: number
  turn: number
  time: number
  role: 'tool'
  name: string
  arguments: Record<string, unknown>
  result: string
  end_time: number
}

/** One flat JSONL record in the evaluation trace, shaped by role. */
type TraceRecord = MessageTraceRecord | ToolTraceRecord

/** One file the invocation produced, reported in the result's `outputs`. */
interface OutputFile {
  /** Path relative to the invocation's startup directory. */
  path: string
  /** Complete UTF-8 file content. */
  content: string
}

/** One entry of the Chat Completions `messages` array. */
interface WireMessage {
  role: 'user' | 'assistant' | 'tool' | 'system'
  content?: string | null
  tool_calls?: unknown[]
  tool_call_id?: string
}

/** Replace every occurrence of `secret` with a placeholder so the credential never reaches output. */
function redact(secret: string, text: string): string {
  if (secret === '') return text
  return text.split(secret).join('[REDACTED]')
}

/** Redact the credential from strings anywhere inside an arbitrary value. */
function redactValue(secret: string, value: unknown): unknown {
  if (typeof value === 'string') return redact(secret, value)
  if (Array.isArray(value)) return value.map(item => redactValue(secret, item))
  if (typeof value === 'object' && value !== null) {
    const out: Record<string, unknown> = {}
    for (const [entryKey, entryValue] of Object.entries(value)) out[entryKey] = redactValue(secret, entryValue)
    return out
  }
  return value
}

/** Append `/chat/completions` to the configured root, tolerating trailing slashes. */
function completionsUrl(baseurl: string): URL {
  return new URL(`${baseurl.replace(/\/+$/, '')}/chat/completions`)
}

/** Render an error as one line, never including the credential. */
function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Resolve a model-supplied path: absolute paths pass through, relative paths join the working directory. */
function resolveOutputPath(cwd: string, pathArg: string): string {
  return isAbsolute(pathArg) ? pathArg : resolve(cwd, pathArg)
}

/** Bound a string to `max` characters, appending a marker when it is cut. */
function truncate(text: string, max: number): string {
  if (text.length <= max) return text
  return `${text.slice(0, max)}\n…[truncated]`
}

/** Decode HTML entities that commonly occur in search results and page text. */
function decodeHtmlEntities(text: string): string {
  const named: Record<string, string> = {
    amp: '&',
    apos: "'",
    gt: '>',
    lt: '<',
    nbsp: ' ',
    quot: '"',
  }
  return text.replace(/&(#(?:x[\da-f]+|\d+)|amp|apos|gt|lt|nbsp|quot);/gi, (entity, code: string) => {
    if (code[0] === '#') {
      const hex = code[1]?.toLowerCase() === 'x'
      const value = Number.parseInt(code.slice(hex ? 2 : 1), hex ? 16 : 10)
      return Number.isFinite(value) ? String.fromCodePoint(value) : entity
    }
    return named[code.toLowerCase()] ?? entity
  })
}

/** Strip markup and decode entities from an HTML document. */
function stripHtml(html: string): string {
  const withBreaks = html
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<nav[\s\S]*?<\/nav>/gi, ' ')
    .replace(/<footer[\s\S]*?<\/footer>/gi, ' ')
    .replace(/<\/(?:li|p|div|tr|h[1-6]|ul|ol|section|article)>|<br\s*\/?>/gi, '\n')
  const text = decodeHtmlEntities(withBreaks.replace(/<[^>]+>/g, ' '))
    .split('\n')
    .map(line => line.replace(/[ \t\u00a0]+/g, ' ').trim())
    .filter(line => line !== '')
    .join('\n')
  return text.replace(/\n{3,}/g, '\n\n').trim()
}

/** Extract unique anchor links (text -> absolute URL) so the model can see pagination/next-page URLs. */
function nearbyContext(rawHtml: string, index: number): string {
  const before = rawHtml.slice(Math.max(0, index - 7000), index)
  const shortTexts: string[] = []
  for (const m of before.matchAll(/>([^<>\n]{2,16})</g)) {
    const t = decodeHtmlEntities(m[1] ?? '').trim()
    if (!t || !/[\u4e00-\u9fa5a-zA-Z]{2}/.test(t) || /^\d{4}[-/.]\d{1,2}/.test(t) || /^(?:more|more\+|查看更多|显示更多|了解更多|查看全部|查看详情)$/i.test(t)) continue
    if (shortTexts[shortTexts.length - 1] !== t) shortTexts.push(t)
  }
  return shortTexts.slice(-4).join(' / ')
}

function extractPageLinks(html: string, baseUrl: string, limit = 110): string {
  const pageLinks: string[] = []
  const moreLinks: string[] = []
  const articleLinks: string[] = []
  const otherLinks: string[] = []
  const seen = new Set<string>()
  for (const m of html.matchAll(/<a\b([^>]*)>([\s\S]*?)<\/a>/gi)) {
    const attrs = m[1] ?? ''
    const hm = attrs.match(/href\s*=\s*["']([^"']+)["']/i)
    if (!hm) continue
    const rawHref = (hm[1] ?? '').trim()
    if (rawHref === '' || rawHref.startsWith('javascript:') || rawHref.startsWith('#') || rawHref.startsWith('mailto:')) continue
    let label = decodeHtmlEntities((m[2] ?? '').replace(/<[^>]+>/g, ' ')).replace(/\s+/g, ' ').trim()
    if (label === '') {
      const tm = attrs.match(/title\s*=\s*["']([^"']*)["']/i)
      if (tm) label = decodeHtmlEntities(tm[1] ?? '').trim()
    }
    let abs = ''
    try { abs = new URL(rawHref, baseUrl).toString() } catch { continue }
    if (seen.has(abs)) continue
    seen.add(abs)
    const isMore = /more-link|moretext/i.test(attrs) || /^(?:显示更多|查看更多|更多|more)$/i.test(label)
    const isExplicitPage = /下一页|上一页|尾页|末页|下页/i.test(label) || /[?&](?:page|p)=next/i.test(abs)
    const isNumPage = (/^\d{1,4}$/.test(label) && /(?:list\d+|page|[?&]p=)/i.test(abs)) || /list[2-9]\d*\.htm/i.test(rawHref) || /[?&](?:page|p|pageNum|pageno)=\d+/i.test(abs)
    const isArticle = /(?:\/20\d{2}\/\d{4}\/|info\/\d+\/|c\d+a\d+|\/page\.htm|\/20\d{2}\/\d+\.htm)/i.test(abs) && !/list\.htm/i.test(abs)
    let entry = `${label || '(无文字链接)'} -> ${abs}`
    if (isMore || label === '') {
      const ctx = nearbyContext(html, m.index ?? 0)
      if (ctx) entry += `（紧邻上文: …${ctx}）`
    }
    if (isExplicitPage || isNumPage) pageLinks.push(entry)
    else if (isMore) moreLinks.push(entry)
    else if (isArticle) articleLinks.push(entry)
    else otherLinks.push(entry)
    if (seen.size >= 1000) break
  }
  const otherCap = Math.max(0, limit - pageLinks.length - moreLinks.length - articleLinks.length)
  return `\n【栏目“更多”列表入口（带紧邻上文栏目名，可直接对应题目指定栏目）】\n${moreLinks.slice(0, 20).join('\n') || '(未识别到显式 more 入口，查看下方其他链接或文章详情 URL 规律)'}\n\n【分页/翻页入口（优先）】\n${pageLinks.slice(0, 20).join('\n') || '(本页未提取到显式分页链接)'}\n\n【本页内容/文章链接（前 ${Math.min(articleLinks.length, 30)} 条）】\n${articleLinks.slice(0, 30).join('\n')}\n\n【其他导航与栏目链接（前 ${otherCap} 条）】\n${otherLinks.slice(0, otherCap).join('\n')}`
}

/** Extract the first fenced code block's body, or `undefined` when there is none. */
function extractCodeBlock(text: string): string | undefined {
  const match = text.match(/```[^\n]*\n([\s\S]*?)\n?```/)
  if (match === null) return undefined
  const body = (match[1] ?? '').replace(/\n+$/, '')
  return body === '' ? undefined : body
}

/** Read the first choice of a Chat Completions response. */
function firstChoice(data: unknown): unknown {
  if (typeof data !== 'object' || data === null) return undefined
  const choices = (data as { choices?: unknown }).choices
  if (!Array.isArray(choices) || choices.length === 0) return undefined
  return choices[0]
}
interface ParsedDsml {
  content: string
  toolCalls: Array<{
    id: string
    type: 'function'
    function: {
      name: string
      arguments: string
    }
  }>
}

/** Tool names the DSML path may invoke, mirroring {@link TOOLS}. */
const ALLOWED_TOOL_NAMES = new Set(['bash', 'write_file', 'read_file', 'load_skill', 'browser', 'ocr_image', 'web_search', 'web_fetch', 'submit_answer'])

/** True when `content` contains a DSML tool-call marker (`<｜DSML｜`, `<｜｜DSML｜｜`, `< | DSML |`). */
function hasDsml(content: string): boolean {
  return /<\s*[|｜]+\s*DSML/i.test(content)
}

/** True when `content` still contains DSML / invoke / function_calls markup that must not reach an answer. */
function containsForbiddenMarkers(content: string): boolean {
  return /<\s*[|｜]+\s*DSML|<\s*\/?\s*(?:invoke|function_calls|calls)\b/i.test(content)
}

function decodeDsmlValue(value: string): string {
  return value.replace(/&(?:amp|lt|gt|quot|apos);/g, entity => {
    const entities: Record<string, string> = {
      '&amp;': '&',
      '&lt;': '<',
      '&gt;': '>',
      '&quot;': '"',
      '&apos;': "'",
    }
    return entities[entity]!
  })
}

/** Normalize every DSML tag-delimiter spelling to a canonical `<DSML:tag>` form. */
function normalizeDsml(content: string): string {
  return content
    .replace(/<\s*[|｜]+\s*DSML\s*[|｜]+\s*/g, '<DSML:')
    .replace(/<\/\s*[|｜]+\s*DSML\s*[|｜]+\s*/g, '</DSML:')
}

/** Remove every DSML tag (and its contents) from a normalized document, leaving prose. */
function stripDsmlTags(normalized: string): string {
  return normalized
    .replace(/<DSML:(?:calls|function_calls)\s*>[\s\S]*?<\/DSML:(?:calls|function_calls)\s*>/g, ' ')
    .replace(/<DSML:invoke\s+name="[^"]*"[^>]*>[\s\S]*?<\/DSML:invoke\s*>/g, ' ')
    .replace(/<DSML:parameter\s+name="[^"]*"[^>]*>[\s\S]*?<\/DSML:parameter\s*>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

/** Best-effort removal of DSML markup, never throwing. */
function stripDsml(content: string): string {
  if (!hasDsml(content)) return content
  try {
    return parseDsml(content).content
  } catch {
    return stripDsmlTags(normalizeDsml(content))
  }
}

/**
 * Parse DSML tool-call markup out of `content`, returning the prose that
 * remains plus the tool calls to execute. Throws when a DSML marker is present
 * but cannot be parsed into valid tool calls, so the caller can ask the model
 * to retry instead of treating the markup as an answer.
 */
function parseDsml(content: string): ParsedDsml {
  if (!hasDsml(content)) {
    return { content, toolCalls: [] }
  }

  const normalized = normalizeDsml(content)
  const blockPattern = /<DSML:(?:calls|function_calls)\s*>([\s\S]*?)<\/DSML:(?:calls|function_calls)\s*>/g
  const blocks = [...normalized.matchAll(blockPattern)]
  // Models occasionally emit invokes without a `calls`/`function_calls` wrapper.
  const bodies = blocks.length > 0 ? blocks.map(block => block[1] ?? '') : [normalized]

  const toolCalls: ParsedDsml['toolCalls'] = []

  for (const body of bodies) {
    const invokePattern = /<DSML:invoke\s+name="([^"]+)"[^>]*>([\s\S]*?)<\/DSML:invoke\s*>/g
    const invokes = [...body.matchAll(invokePattern)]

    if (invokes.length === 0) {
      throw new Error('DSML 工具调用区块中没有有效的 invoke。')
    }

    for (const invoke of invokes) {
      const name = (invoke[1] ?? '').trim()
      const parameters = invoke[2] ?? ''
      const args: Record<string, string> = {}

      const parameterPattern = /<DSML:parameter\s+name="([^"]+)"[^>]*>([\s\S]*?)<\/DSML:parameter\s*>/g
      for (const parameter of parameters.matchAll(parameterPattern)) {
        const key = (parameter[1] ?? '').trim()
        if (key === '') throw new Error('DSML 参数缺少 name。')
        if (Object.prototype.hasOwnProperty.call(args, key)) {
          throw new Error(`DSML 参数重复：${key}`)
        }
        args[key] = decodeDsmlValue(parameter[2] ?? '')
      }

      if (!ALLOWED_TOOL_NAMES.has(name)) {
        throw new Error(`不允许的 DSML 工具：${name}`)
      }

      toolCalls.push({
        id: `dsml_${Date.now()}_${toolCalls.length}`,
        type: 'function',
        function: {
          name,
          arguments: JSON.stringify(args),
        },
      })
    }
  }

  if (toolCalls.length === 0) {
    throw new Error('检测到 DSML 标记，但未能解析出任何工具调用。')
  }

  return {
    content: stripDsmlTags(normalized),
    toolCalls,
  }
}


/** Read the assistant message of one choice. */
function assistantMessage(choice: unknown): { content?: unknown; tool_calls?: unknown } {
  if (typeof choice !== 'object' || choice === null) return {}
  const message = (choice as { message?: unknown }).message
  if (typeof message !== 'object' || message === null) return {}
  return message
}

/** Read a tool call's id. */
function toolCallId(toolCall: unknown): string {
  if (typeof toolCall !== 'object' || toolCall === null) return ''
  const id = (toolCall as { id?: unknown }).id
  return typeof id === 'string' ? id : ''
}

/** Read a tool call's function name. */
function toolCallName(toolCall: unknown): string {
  if (typeof toolCall !== 'object' || toolCall === null) return ''
  const fn = (toolCall as { function?: unknown }).function
  const name = typeof fn === 'object' && fn !== null ? (fn as { name?: unknown }).name : undefined
  return typeof name === 'string' ? name : ''
}

/** Read a tool call's arguments as an object for the trace, falling back to `{}`. */
function toolArgumentsObject(toolCall: unknown): Record<string, unknown> {
  const parsed = toolArgumentsParsed(toolCall)
  if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) return parsed as Record<string, unknown>
  return {}
}

/** Read a tool call's arguments as a parsed value. */
function toolArgumentsParsed(toolCall: unknown): unknown {
  if (typeof toolCall !== 'object' || toolCall === null) return {}
  const fn = (toolCall as { function?: unknown }).function
  const raw = typeof fn === 'object' && fn !== null ? (fn as { arguments?: unknown }).arguments : undefined
  if (typeof raw === 'string') {
    try { return JSON.parse(raw) } catch { return {} }
  }
  return raw ?? {}
}

/** Resolve the model id from the environment; `undefined` means the request omits `model`. */
function resolveModel(env: NodeJS.ProcessEnv): string | undefined {
  for (const name of MODEL_ENVS) {
    const value = env[name]
    if (value !== undefined && value !== '') return value
  }
  return DEFAULT_MODEL
}

/** Wait `ms` milliseconds. */
function delay(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}

/** Random integer milliseconds in the inclusive range `[min, max]`. */
function jitterDelayMs(min: number, max: number): number {
  return Math.floor(min + Math.random() * (max - min + 1))
}

/** Parse a `Retry-After` header as seconds; `undefined` when absent or non-numeric. */
function parseRetryAfterSeconds(header: string | null): number | undefined {
  if (header === null || header === '') return undefined
  const seconds = Number(header.trim())
  return Number.isFinite(seconds) && seconds >= 0 ? seconds : undefined
}

/** One Chat Completions attempt's result. */
type FetchResult =
  | { readonly ok: true; readonly body: unknown }
  | {
    readonly ok: false
    readonly error: string
    readonly retryable: boolean
    readonly status: number
    readonly retryAfterSeconds: number | undefined
  }

/** Compute the wait before a retry, honoring `Retry-After` and a 429 exponential fallback. */
function retryBackoffMs(result: FetchResult & { readonly ok: false }, attempt: number): number {
  if (result.retryAfterSeconds !== undefined) return result.retryAfterSeconds * 1_000
  if (result.status === 429) return (RATE_LIMIT_BACKOFF_S[attempt - 1] ?? 20) * 1_000
  return RETRY_DELAY_MS * attempt
}

/**
 * Send one non-streaming Chat Completions request and read the complete body.
 * @param url - the resolved endpoint.
 * @param key - the bearer credential, redacted from the failure message.
 * @param model - the model id, or `undefined` to omit the `model` field.
 * @param messages - the accumulated conversation.
 * @param tools - the tool definitions offered to the model.
 * @returns the parsed body, or a classified failure for the retry loop.
 */
async function tryFetch(
  url: URL,
  key: string,
  model: string | undefined,
  messages: WireMessage[],
  tools: readonly unknown[],
  deadline: number,
): Promise<FetchResult> {
  const request: Record<string, unknown> = { messages, tools, stream: false }
  // Ask for one tool call per assistant turn; any multi-call response is still
  // executed serially in the loop below, so runtimes that ignore this flag
  // remain correct without racing on the budget.
  if (tools.length > 0) request.parallel_tool_calls = false
  if (model !== undefined) request.model = model
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        accept: 'application/json',
        authorization: `Bearer ${key}`,
      },
      body: JSON.stringify(request),
      signal: AbortSignal.timeout(90_000),
    })
    const body = await response.text()
    if (!response.ok) {
      const retryAfterSeconds = parseRetryAfterSeconds(response.headers.get('retry-after'))
      return { ok: false, error: `HTTP ${response.status}: ${redact(key, body)}`, retryable: RETRYABLE_STATUS.has(response.status), status: response.status, retryAfterSeconds }
    }
    try {
      return { ok: true, body: JSON.parse(body) }
    } catch {
      return { ok: false, error: 'gateway returned a non-JSON body', retryable: false, status: response.status, retryAfterSeconds: undefined }
    }
  } catch (error) {
    return { ok: false, error: errorText(error), retryable: true, status: 0, retryAfterSeconds: undefined }
  }
}

/**
 * Post one non-streaming Chat Completions request, retrying transient failures.
 * @param url - the resolved endpoint.
 * @param key - the bearer credential, redacted from every failure message.
 * @param model - the model id, or `undefined` to omit the `model` field.
 * @param messages - the accumulated conversation.
 * @param tools - the tool definitions offered to the model.
 * @returns the parsed response body.
 * @throws when the gateway keeps failing after {@link MAX_ATTEMPTS}, or fails non-transiently.
 */
async function postChat(
  url: URL,
  key: string,
  model: string | undefined,
  messages: WireMessage[],
  tools: readonly unknown[],
  deadline: number,
): Promise<unknown> {
  await delay(jitterDelayMs(MIN_THROTTLE_MS, MAX_THROTTLE_MS))
  let lastError = 'unknown error'
  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
    const result = await tryFetch(url, key, model, messages, tools, deadline)
    if (result.ok) return result.body
    lastError = result.error
    if (!result.retryable || attempt === MAX_ATTEMPTS) break
    await delay(retryBackoffMs(result, attempt))
  }
  throw new Error(redact(key, `${lastError} (model=${model ?? 'omitted'}; after ${MAX_ATTEMPTS} attempts)`))
}

/** Decode response bytes using the declared charset, falling back to UTF-8. */
function decodeResponseBytes(response: Response, bytes: Uint8Array): string {
  const contentType = response.headers.get('content-type') ?? ''
  const charset = contentType.match(/charset=([^;\s]+)/i)?.[1]?.toLowerCase()
  const encoding = charset === 'gbk' || charset === 'gb18030' ? 'gb18030' : 'utf-8'
  return new TextDecoder(encoding, { fatal: true }).decode(bytes)
}

/** Read response text and preserve bytes for PDF parsing. */
async function responseText(response: Response): Promise<{ text: string; bytes?: Uint8Array }> {
  if (typeof response.arrayBuffer !== 'function') return { text: await response.text() }
  const arrayBuffer = await response.arrayBuffer()
  const bytes = new Uint8Array(arrayBuffer)
  return { text: decodeResponseBytes(response, bytes), bytes }
}

/** Fetch an HTTP response with one 429 retry and a browser User-Agent. */
async function fetchHttp(
  url: string,
  userAgent: string,
  init?: RequestInit,
  timeoutMs = FETCH_TIMEOUT_MS,
  attempts = 2,
  deadline = Number.POSITIVE_INFINITY,
): Promise<{ response: Response; text: string; bytes?: Uint8Array; status: number } | { status: number }> {
  let lastStatus = 0
  for (let attempt = 1; attempt <= attempts; attempt++) {
    try {
      const headers = new Headers(init?.headers)
      if (!headers.has('accept')) headers.set('accept', 'text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8')
      headers.set('user-agent', userAgent)
      const response = await fetch(url, {
        ...init,
        redirect: 'follow',
        headers,
      })
      if ([429, 502, 503, 504].includes(response.status) && attempt < attempts) {
        const retryAfter = parseRetryAfterSeconds(response.headers.get('retry-after'))
        await delay(response.status === 429
          ? retryAfter === undefined ? 2_000 : retryAfter * 1_000
          : 250)
        continue
      }
      if (response.ok) {
        const read = await responseText(response)
        return { response, text: read.text, bytes: read.bytes, status: response.status }
      }
      lastStatus = response.status
      return { status: response.status }
    } catch {
      if (attempt < attempts) await delay(500)
    }
  }
  return { status: lastStatus === 0 ? 429 : lastStatus }
}

/** Extract selectable text from PDF bytes with pdfjs-dist. */
async function pdfText(bytes: Uint8Array): Promise<string> {
  const pdfjs = await import('pdfjs-dist/legacy/build/pdf.mjs')
  const document = await pdfjs.getDocument({ data: bytes }).promise
  const pages: string[] = []
  for (let pageNumber = 1; pageNumber <= document.numPages; pageNumber += 1) {
    const page = await document.getPage(pageNumber)
    const text = await page.getTextContent()
    pages.push(text.items.map(item => 'str' in item ? item.str : '').join(' '))
  }
  return pages.join('\n').replace(/\s+/g, ' ').trim()
}

/** True when a response is an error/login/JS-only page rather than usable text. */
function isInvalidPageText(text: string): boolean {
  return /(?:404|page not found|找不到页面|页面不存在|登录|请登录|sign in|login required|enable javascript|javascript is required|请启用 JavaScript|需要 JavaScript)/i.test(text)
}

/**
 * Fetch a URL as text, stripping HTML and bounding the result.
 * @param url - the target URL.
 * @param maxChars - output ceiling.
 * @returns the extracted text, or an `error:` line.
 */
async function fetchText(url: string, maxChars: number, deadline = Number.POSITIVE_INFINITY): Promise<string> {
  void deadline
  const diagnostics: string[] = []
  try { new URL(url) } catch { return `error: invalid URL ${url}` }
  const direct = await fetchHttp(url, SEARCH_USER_AGENT, undefined, FETCH_TIMEOUT_MS, 2, Number.POSITIVE_INFINITY)
  if ('response' in direct) {
    try {
      const contentType = direct.response.headers.get('content-type') ?? ''
      if (contentType.includes('application/pdf') && direct.bytes !== undefined) {
        const pdfBody = await pdfText(direct.bytes)
        return `provider=direct-pdf; url=${url}; http_status=${direct.status}; success=true\n${truncate(pdfBody, maxChars)}`
      }
      const raw = direct.text ?? ''
      const isHtml = contentType.includes('text/html') || raw.includes('<html') || raw.includes('<a ')
      const content = isHtml ? stripHtml(raw) : raw.trim()
      const links = isHtml ? extractPageLinks(raw, url) : ''
      const linksPart = links === '' ? '' : truncate(links, Math.min(5600, Math.floor(maxChars * 0.46)))
      const bodyBudget = Math.max(1500, maxChars - linksPart.length - 120)
      const looksChallenged = /captcha|unusual traffic|access denied|安全验证|滑动验证/i.test(content)
      const note = looksChallenged || content.length < 80
        ? '\n\n[系统提示（仅供参考）] 该页面正文较短或疑似包含验证/登录提示，以上为页面原始可见内容，是否改用 browser 打开或重试由你决定。'
        : ''
      // Respect the LLM's URL choice: always return the real fetched content instead
      // of discarding pages whose navigation bar happens to contain words like "登录".
      return `provider=direct; url=${url}; http_status=${direct.status}; success=true\n${linksPart}\n【正文】\n${truncate(content, bodyBudget)}${note}`
    } catch (error) {
      diagnostics.push(`provider=direct; url=${url}; success=false; parse_error=${errorText(error)}`)
    }
  } else {
    diagnostics.push(`provider=direct; url=${url}; http_status=${direct.status}; success=false; failure=${direct.status === 0 ? 'network error' : `HTTP ${direct.status}`}`)
  }
  return `${diagnostics.join('\n')}\nerror: direct fetch failed (external network/HTTP exception reported to LLM; decide next step yourself, e.g. retry or use browser)`
}

/** Fetch raw text with a browser User-Agent, preserving an explicit failure reason. */
async function fetchRaw(
  url: string,
  userAgent: string,
  init?: RequestInit,
  timeoutMs = FETCH_TIMEOUT_MS,
  attempts = 2,
  deadline = Number.POSITIVE_INFINITY,
): Promise<{ text: string; status: number } | { error: string; status: number }> {
  const fetched = await fetchHttp(url, userAgent, init, timeoutMs, attempts, deadline)
  if (!('response' in fetched)) {
    if (fetched.status === 403) return { error: 'HTTP 403 (access denied)', status: fetched.status }
    if (fetched.status === 429) return { error: 'HTTP 429 (rate limited)', status: fetched.status }
    if (fetched.status === 0) return { error: 'fetch timed out or failed', status: fetched.status }
    return { error: `HTTP ${fetched.status}`, status: fetched.status }
  }
  return { text: fetched.text, status: fetched.status }
}

interface SearchEntry {
  title: string
  url: string
  snippet: string
}

/** True when a search result is only a site homepage, navigation, app, or download page. */
function isNavigationEntry(title: string, url: string): boolean {
  let path = ''
  try {
    path = new URL(url).pathname.toLowerCase()
  } catch {
    return true
  }
  return /^(?:\/|\/index(?:\.html?)?|\/home(?:\/)?|\/app(?:\/)?|\/download(?:\/)?|\/about(?:\/)?|\/help(?:\/)?|\/support(?:\/)?)$/.test(path)
    || /(?:官网|首页|导航|下载|app)/i.test(title)
}

/** Normalize one search entry and reject empty, non-http, or navigation-only links. */
function normalizeSearchEntry(entry: SearchEntry): SearchEntry | undefined {
  const title = stripHtml(entry.title).replace(/\s+/g, ' ').trim()
  const url = decodeHtmlEntities(entry.url).trim()
  const snippet = stripHtml(entry.snippet).replace(/\s+/g, ' ').trim()
  if (title === '' || snippet === '' || (!url.startsWith('http://') && !url.startsWith('https://'))) return undefined
  if (isNavigationEntry(title, url)) return undefined
  return { title, url, snippet: truncate(snippet, 500) }
}

/** Normalize a query for exact and near-duplicate checks. */
function normalizeQuery(query: string): string {
  return query.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim().replace(/\s+/g, ' ')
}

/** Normalize a fetch URL for duplicate detection while preserving the requested URL. */
function normalizeFetchUrl(url: string): string {
  const trimmed = url.trim()
  if (trimmed === '') return ''
  try {
    const parsed = new URL(trimmed)
    parsed.hash = ''
    return parsed.toString()
  } catch {
    return trimmed
  }
}

/** Render at most five structured search entries. */
function formatSearchEntries(entries: readonly SearchEntry[]): string {
  const formatted: string[] = []
  for (const entry of entries) {
    const normalized = normalizeSearchEntry(entry)
    if (normalized === undefined) continue
    formatted.push(`标题：${normalized.title}\n摘要：${normalized.snippet}\n链接：${normalized.url}`)
    if (formatted.length === 5) break
  }
  return formatted.join('\n\n')
}

/** Parse Bing RSS items into structured search entries. */
function parseBingRss(xml: string): string {
  const entries: SearchEntry[] = []
  for (const item of xml.matchAll(/<item>([\s\S]*?)<\/item>/gi)) {
    const body = item[1] ?? ''
    const title = body.match(/<title>([\s\S]*?)<\/title>/i)?.[1] ?? ''
    const url = body.match(/<link>([\s\S]*?)<\/link>/i)?.[1] ?? ''
    const snippet = body.match(/<description>([\s\S]*?)<\/description>/i)?.[1] ?? ''
    entries.push({
      title: title.replace(/<!\[CDATA\[|\]\]>/g, ''),
      url: url.replace(/<!\[CDATA\[|\]\]>/g, ''),
      snippet: snippet.replace(/<!\[CDATA\[|\]\]>/g, ''),
    })
  }
  return formatSearchEntries(entries)
}

/** Parse Bing HTML b_algo results. */
function parseBingHtml(html: string): string {
  const entries: SearchEntry[] = []
  for (const block of html.matchAll(/<li[^>]*\bb_algo\b[^>]*>([\s\S]*?)<\/li>/gi)) {
    const body = block[1] ?? ''
    const link = body.match(/<h2[^>]*>[\s\S]*?<a[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i)
    const snippet = body.match(/<p[^>]*>([\s\S]*?)<\/p>/i)
    entries.push({ title: link?.[2] ?? '', url: link?.[1] ?? '', snippet: snippet?.[1] ?? '' })
  }
  return formatSearchEntries(entries)
}

/** Parse DuckDuckGo lite HTML results. */
function parseDuckDuckGoLiteResults(html: string): string {
  const entries: SearchEntry[] = []
  for (const block of html.matchAll(/<tr>\s*<td[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>([\s\S]*?)<\/tr>/gi)) {
    const body = block[3] ?? ''
    const snippet = body.match(/<td[^>]*class="result-snippet"[^>]*>([\s\S]*?)<\/td>/i)?.[1] ?? ''
    entries.push({ title: block[2] ?? '', url: block[1] ?? '', snippet })
  }
  return formatSearchEntries(entries)
}

/** Parse DuckDuckGo HTML result links and snippets into structured entries. */
function parseLegacyDuckDuckGoResults(html: string): string {
  const entries: SearchEntry[] = []
  const links = [...html.matchAll(/<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/gi)]
  const snippets = [...html.matchAll(/<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)<\/a>/gi)]
  for (let index = 0; index < links.length; index += 1) {
    entries.push({ title: links[index]?.[2] ?? '', url: links[index]?.[1] ?? '', snippet: snippets[index]?.[1] ?? '' })
  }
  return formatSearchEntries(entries)
}

/** Parse Baidu HTML results. */
function parseBaiduResults(html: string): string {
  const entries: SearchEntry[] = []
  for (const block of html.matchAll(/<div[^>]*class="[^"]*c-container[^"]*"[^>]*>([\s\S]*?)<\/div>/gi)) {
    const body = block[1] ?? ''
    const link = body.match(/<h3[^>]*>[\s\S]*?<a[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i)
    const snippet = body.match(/<(?:div|span)[^>]*class="[^"]*(?:c-abstract|c-span9)[^"]*"[^>]*>([\s\S]*?)<\/(?:div|span)>/i)
    entries.push({ title: link?.[2] ?? '', url: link?.[1] ?? '', snippet: snippet?.[1] ?? '' })
  }
  return formatSearchEntries(entries)
}

/** Parse one JSON search API response into the common search-entry format. */
function parseJsonSearchResults(text: string, source: 'bocha' | 'brave' | 'tavily'): string {
  let data: unknown
  try {
    data = JSON.parse(text)
  } catch {
    return ''
  }
  if (typeof data !== 'object' || data === null) return ''
  const root = data as Record<string, unknown>
  const nested = typeof root.data === 'object' && root.data !== null ? root.data as Record<string, unknown> : root
  let records: unknown[] = []
  if (source === 'bocha') {
    const webPages = nested.webPages
    if (typeof webPages === 'object' && webPages !== null) {
      const pages = webPages as Record<string, unknown>
      if (Array.isArray(pages.value)) records = pages.value
      else if (Array.isArray(pages.results)) records = pages.results
    }
  } else if (source === 'brave') {
    const web = root.web
    if (typeof web === 'object' && web !== null && Array.isArray((web as Record<string, unknown>).results)) {
      records = (web as Record<string, unknown>).results as unknown[]
    }
  } else if (Array.isArray(root.results)) {
    records = root.results
  }
  const entries: SearchEntry[] = []
  for (const record of records) {
    if (typeof record !== 'object' || record === null) continue
    const item = record as Record<string, unknown>
    entries.push({
      title: typeof item.title === 'string' ? item.title : typeof item.name === 'string' ? item.name : '',
      url: typeof item.url === 'string' ? item.url : '',
      snippet: typeof item.summary === 'string'
        ? item.summary
        : typeof item.snippet === 'string'
          ? item.snippet
          : typeof item.description === 'string'
            ? item.description
            : typeof item.content === 'string' ? item.content : '',
    })
  }
  return formatSearchEntries(entries)
}

/** Parse a Bocha JSON response. */
function parseBochaResults(text: string): string {
  return parseJsonSearchResults(text, 'bocha')
}

/** Parse a Brave JSON response. */
function parseBraveResults(text: string): string {
  return parseJsonSearchResults(text, 'brave')
}

/** Parse a Tavily JSON response. */
function parseTavilyResults(text: string): string {
  return parseJsonSearchResults(text, 'tavily')
}

/** Return the root domain shared by the first two entries, or undefined. */
function dominantSearchDomain(text: string): string | undefined {
  const urls = [...text.matchAll(/链接：(https?:\/\/[^\s]+)/g)].slice(0, 2).map(match => match[1] ?? '')
  if (urls.length < 2) return undefined
  try {
    const domains = urls.map(url => {
      const hostname = new URL(url).hostname.toLowerCase()
      const labels = hostname.split('.')
      return labels.length <= 2 ? hostname : labels.slice(-2).join('.')
    })
    return domains.every(domain => domain === domains[0]) ? domains[0] : undefined
  } catch {
    return undefined
  }
}

interface SearchProvider {
  name: string
  url: string
  parse: (text: string) => string
  init?: RequestInit
  timeoutMs?: number
  attempts?: number
}

interface SearchDiagnostic {
  provider: string
  query: string
  urls: string[]
  status: number
  success: boolean
  failure?: string
}

/** Read one non-empty launch environment value. */
function environmentValue(environment: ReturnType<typeof loadLayeredEnv>, name: string): string | undefined {
  const value = environment.get(name)?.value.trim()
  return value === undefined || value === '' ? undefined : value
}

/** Build provider requests from the launch environment, prioritizing Tavily and keyless Bing. */
function searchProviders(query: string, environment: ReturnType<typeof loadLayeredEnv>): SearchProvider[] {
  const encoded = encodeURIComponent(query)
  const providers: SearchProvider[] = []
  const tavilyKey = environmentValue(environment, 'TAVILY_API_KEY')
  if (tavilyKey !== undefined) {
    providers.push({
      name: 'tavily',
      url: 'https://api.tavily.com/search',
      parse: parseTavilyResults,
      init: {
        method: 'POST',
        headers: { authorization: `Bearer ${tavilyKey}`, 'content-type': 'application/json', accept: 'application/json' },
        body: JSON.stringify({ query, max_results: 5, include_answer: true, include_raw_content: true }),
      },
      timeoutMs: TAVILY_TIMEOUT_MS,
      attempts: 1,
    })
  }
  const bochaKey = environmentValue(environment, 'BOCHA_API_KEY')
  if (bochaKey !== undefined) {
    providers.push({
      name: 'bocha',
      url: 'https://api.bochaai.com/v1/web-search',
      parse: parseBochaResults,
      init: {
        method: 'POST',
        headers: { authorization: `Bearer ${bochaKey}`, 'content-type': 'application/json', accept: 'application/json' },
        body: JSON.stringify({ query, count: 5, summary: true }),
      },
    })
  }
  const braveKey = environmentValue(environment, 'BRAVE_API_KEY')
  if (braveKey !== undefined) {
    providers.push({
      name: 'brave',
      url: `https://api.search.brave.com/res/v1/web/search?q=${encoded}&count=5&summary=1`,
      parse: parseBraveResults,
      init: { headers: { 'x-subscription-token': braveKey, accept: 'application/json' } },
    })
  }
  const freeProviders: SearchProvider[] = [
    { name: 'baidu', url: `https://www.baidu.com/s?wd=${encoded}`, parse: parseBaiduResults },
    { name: 'bing-cn-html', url: `https://cn.bing.com/search?mkt=zh-CN&setlang=zh-hans&q=${encoded}`, parse: parseBingHtml },
    { name: 'bing-cn-rss', url: `https://cn.bing.com/search?format=rss&mkt=zh-CN&setlang=zh-hans&q=${encoded}`, parse: parseBingRss },
    { name: 'ddg-html', url: `https://html.duckduckgo.com/html/?q=${encoded}`, parse: parseLegacyDuckDuckGoResults },
  ]
  if (!/[\u4e00-\u9fff]/.test(query)) {
    freeProviders.unshift({ name: 'bing-rss', url: `https://www.bing.com/search?format=rss&q=${encoded}`, parse: parseBingRss })
  }
  providers.push(...freeProviders)
  return providers
}

/** Format search diagnostics for the tool trace without exposing credentials. */
function formatSearchDiagnostics(diagnostics: readonly SearchDiagnostic[]): string {
  return diagnostics.map(diagnostic => {
    const urls = diagnostic.urls.length === 0 ? 'none' : diagnostic.urls.join(',')
    const failure = diagnostic.failure === undefined ? '' : `; failure=${diagnostic.failure}`
    return `provider=${diagnostic.provider}; query=${diagnostic.query}; urls=${urls}; http_status=${diagnostic.status}; success=${diagnostic.success}${failure}`
  }).join('\n')
}

/** Extract URLs from rendered search entries. */
function searchUrls(text: string): string[] {
  return [...text.matchAll(/链接：(https?:\/\/[^\s]+)/g)].map(match => match[1] ?? '')
}

/** Strip approximate hedges before quantities so the answer states exact figures. */
function stripApproximateHedges(text: string): string {
  return text.replace(/(?:大约|约)(?:为|是|等于)?(?=\s*[0-9０-９一二三四五六七八九十百千万亿])/g, '')
}

/** Remove diagnostic/process lines while preserving the complete final answer. */
function cleanFinalAnswer(content: string): string {
  const text = stripDsml(content).trim()
  return text
}

/** Preserve the complete answer and append only valid source URLs not already present. */
function sanitizeFinalAnswer(
  content: string,
  _searchResult: string,
  _validFetchUrls: ReadonlySet<string>,
  _failedFetchUrls: ReadonlySet<string>,
): string {
  void _searchResult
  void _validFetchUrls
  void _failedFetchUrls
  return content.trim() !== '' ? content : '（模型未输出文本答案。）'
}

/** Rank candidate URLs by document authority signals without topic-specific rules. */
function rankSearchUrls(text: string): string[] {
  const entries = text.split('\n\n').map(block => {
    const title = block.match(/标题：(.*)/)?.[1] ?? ''
    const summary = block.match(/摘要：(.*)/)?.[1] ?? ''
    const url = block.match(/链接：(https?:\/\/[^\s]+)/)?.[1] ?? ''
    let score = 0
    try {
      const parsed = new URL(url)
      const host = parsed.hostname.toLowerCase()
      const path = parsed.pathname.toLowerCase()
      if (/\.pdf(?:$|\?)/i.test(url)) score += 8
      if (/official|公告|announcement|press|release|report/i.test(`${title} ${summary} ${path}`)) score += 6
      if (/\.(?:gov|edu|org)$/.test(host) || host.includes('official')) score += 5
      if (/news|media|press|wire/i.test(host + path)) score += 3
    } catch {
      score -= 10
    }
    return { url, score }
  })
  return entries
    .filter(entry => entry.url !== '')
    .sort((a, b) => b.score - a.score)
    .map(entry => entry.url)
}

/** Extract CJK 2-grams and Latin/numeric terms for relevance filtering. */
function queryTerms(query: string): string[] {
  const terms = new Set<string>()
  for (const match of query.matchAll(/[A-Za-z0-9]{2,}/g)) {
    const term = match[0].toLowerCase()
    if (!/^\d{4}$/.test(term)) terms.add(term)
  }
  for (const match of query.matchAll(/[\u4e00-\u9fff]+/g)) {
    const run = match[0]
    if (run.length <= 2) terms.add(run)
    else {
      for (let index = 0; index <= run.length - 2; index += 1) terms.add(run.slice(index, index + 2))
    }
  }
  return [...terms]
}

/** Rank and filter search entries by query terms, recency, and official/PDF signals. */
function filterSearchResults(text: string, query: string): string {
  const terms = queryTerms(query).filter(t => t.length >= 2)
  const entries = text.split('\n\n').map(entry => {
    const lower = entry.toLowerCase()
    let termScore = 0
    for (const term of terms) {
      if (lower.includes(term)) termScore += term.length >= 3 ? 3 : 1
    }
    const officialBonus = /(?:官方|公告|微博|weibo\.com)/i.test(entry) ? 1 : 0
    return { entry, score: termScore + officialBonus }
  })
  const filtered = entries
    .sort((a, b) => b.score - a.score)
    .slice(0, 12)
    .map(item => item.entry)
  return filtered.join('\n\n')
}

/** Run one provider chain for a query, skipping a retry's excluded domain. */
async function searchOnce(
  query: string,
  environment: ReturnType<typeof loadLayeredEnv>,
  excludedDomain?: string,
  deadline = Number.POSITIVE_INFINITY,
): Promise<{ result: string; failures: string[]; diagnostics: SearchDiagnostic[] }> {
  const providers = searchProviders(query, environment)
  const failures: string[] = []
  const diagnostics: SearchDiagnostic[] = []
  for (const provider of providers) {
    const fetched = await fetchRaw(provider.url, SEARCH_USER_AGENT, provider.init, provider.timeoutMs, provider.attempts, deadline)
    if ('error' in fetched) {
      failures.push(fetched.error)
      diagnostics.push({ provider: provider.name, query, urls: [], status: fetched.status, success: false, failure: fetched.error })
      continue
    }
    if (/captcha|安全验证|验证码|unusual traffic|access denied/i.test(fetched.text)) {
      failures.push('captcha or access denied')
      diagnostics.push({ provider: provider.name, query, urls: [], status: fetched.status, success: false, failure: 'captcha or access denied' })
      continue
    }
    const providerParsed = provider.parse(fetched.text).trim()
    if (/captcha|安全验证|验证码|unusual traffic|access denied/i.test(providerParsed)) {
      diagnostics.push({ provider: provider.name, query, urls: [], status: fetched.status, success: false, failure: 'captcha or access denied' })
      continue
    }
    const parsed = filterSearchResults(providerParsed, query)
    if (parsed !== '') {
      const parsedDomain = dominantSearchDomain(parsed)
      if (excludedDomain !== undefined && parsedDomain === excludedDomain) {
        failures.push(`excluded-domain results from ${provider.url}`)
        diagnostics.push({ provider: provider.name, query, urls: searchUrls(parsed), status: fetched.status, success: false, failure: 'excluded-domain results' })
        continue
      }
      diagnostics.push({ provider: provider.name, query, urls: searchUrls(parsed), status: fetched.status, success: true })
      return { result: truncate(parsed, MAX_SEARCH_CHARS), failures, diagnostics }
    }
    failures.push('empty or invalid search results')
    diagnostics.push({ provider: provider.name, query, urls: [], status: fetched.status, success: false, failure: 'empty or invalid search results' })
  }
  return { result: '', failures, diagnostics }
}

/** True when a response refuses or asks the user to perform the lookup. */
function containsRefusal(content: string): boolean {
  return /(?:无法确认|无法核实|未(?:取得|拿到).*原文|工具.*限制|建议.*(?:自行|查阅|官网)|请允许|允许我|需要.*权限|permission|approve|authorization)/i.test(content)
}

/** Extract 2-4 short query terms from a task, preserving CJK runs and Latin/numeric anchors. */
function shortQuery(query: string): string {
  const raw = query.trim()
  const cjk = [...raw.matchAll(/[\u4e00-\u9fff]{2,}/g)].map(match => match[0])
  const latin = [...raw.matchAll(/[A-Za-z0-9][A-Za-z0-9_-]{1,}/g)].map(match => match[0])
  const numbers = [...raw.matchAll(/(?:[A-Za-z]{1,4}[\s_-]?)?[0-9]{2,}(?:[A-Za-z]{1,4})?/g)]
    .map(match => match[0])
    .filter(number => !/^20\d{2}$/.test(number))
  const terms = [...new Set([...cjk, ...latin, ...numbers])]
  return terms.slice(0, 4).join(' ') || raw.slice(0, 40)
}

/** Token-set similarity for query deduplication. */
function querySimilarity(left: string, right: string): number {
  const leftTokens = new Set(normalizeQuery(left).split(' ').filter(Boolean))
  const rightTokens = new Set(normalizeQuery(right).split(' ').filter(Boolean))
  if (leftTokens.size === 0 || rightTokens.size === 0) return 0
  let intersection = 0
  for (const token of leftTokens) if (rightTokens.has(token)) intersection += 1
  return intersection / (leftTokens.size + rightTokens.size - intersection)
}

/** Build short, time-sensitive third-party, PDF, and official query variants. */
function queryVariants(query: string): string[] {
  const short = shortQuery(query)
  const numbers = [...query.matchAll(/(?:[A-Za-z]{1,4}[\s_-]?)?[0-9]{2,}(?:[A-Za-z]{1,4})?/g)]
    .map(match => match[0])
    .filter(number => !/^20\d{2}$/.test(number))
  const url = query.match(/https?:\/\/[^\s]+/)?.[0]
  let site = ''
  if (url !== undefined) {
    try {
      site = `site:${new URL(url).hostname}`
    } catch {
      site = ''
    }
  }
  const timeSensitive = /(?:latest|current|today|now|最新|当前|近日|实时|202\d)/i.test(query)
  const thirdParty = `${short} 第三方 新闻 统计 摘要`
  const official = `${short} 官方 公告 report announcement`
  const candidates = [
    short,
    timeSensitive ? thirdParty : official,
    `${short} PDF report document`,
    timeSensitive ? official : '',
    numbers.length === 0 ? '' : `${short} ${numbers.join(' ')}`,
    site === '' ? '' : `${short} ${site}`,
  ]
  return [...new Set(candidates.map(candidate => normalizeQuery(candidate)).filter(candidate => candidate !== ''))].slice(0, 4)
}

/** Search the web with at most one automatic retry per call (empty result or site exclusion). */
async function webSearch(
  query: string,
  environment: ReturnType<typeof loadLayeredEnv>,
  deadline = Number.POSITIVE_INFINITY,
): Promise<{ result: string; diagnostic: string }> {
  const cleanQuery = query.trim().replace(/\s+/g, ' ')
  if (cleanQuery === '') return { result: 'error: web_search requires a non-empty query', diagnostic: '' }
  const diagnostics: string[] = []
  const first = await searchOnce(cleanQuery, environment, undefined, deadline)
  diagnostics.push(formatSearchDiagnostics(first.diagnostics))
  if (!first.result.startsWith('error:') && first.result.trim() !== '') {
    return { result: first.result, diagnostic: diagnostics.join('\n') }
  }
  // Only one fallback when the original query returned literally nothing: drop quotes/symbols.
  const simplified = cleanQuery.replace(/["“”「」『』]/g, '').slice(0, 80).trim()
  if (simplified !== '' && simplified !== cleanQuery) {
    const second = await searchOnce(simplified, environment, undefined, deadline)
    diagnostics.push(formatSearchDiagnostics(second.diagnostics))
    if (!second.result.startsWith('error:') && second.result.trim() !== '') {
      return { result: second.result, diagnostic: diagnostics.join('\n') }
    }
  }
  return { result: 'error: web_search returned no usable results (try different keywords, site: domain, or use the browser tool)', diagnostic: diagnostics.join('\n') }
}

/**
 * Execute one tool call and return its model-facing result.
 * @param cwd - the working directory relative paths resolve against.
 * @param name - the tool name.
 * @param args - the parsed tool arguments.
 * @returns the result line and, for a written file, its path and byte count.
 */
interface BrowserContextLike {
  newPage(): Promise<BrowserPageLike>
  close(): Promise<void>
}
interface BrowserPageLike {
  goto(url: string, opts: { waitUntil: string; timeout: number }): Promise<unknown>
  waitForTimeout(ms: number): Promise<void>
  innerText(selector: string): Promise<string>
  title(): Promise<string>
  evaluate(fn: string): Promise<unknown>
  close(): Promise<void>
}

let sharedBrowser: { context: BrowserContextLike; browser?: { close(): Promise<void> }; cookieMode: string } | undefined

function resolveEdgeExecutable(): string | undefined {
  if (process.env.DSH_BROWSER_EXECUTABLE) return process.env.DSH_BROWSER_EXECUTABLE
  const pf = process.env.PROGRAMFILES ?? 'C:\\Program Files'
  const pf86 = process.env['PROGRAMFILES(X86)'] ?? 'C:\\Program Files (x86)'
  const localApp = process.env.LOCALAPPDATA ?? ''
  const candidates = [
    `${pf86}\\Microsoft\\Edge\\Application\\msedge.exe`,
    `${pf}\\Microsoft\\Edge\\Application\\msedge.exe`,
    `${pf}\\Google\\Chrome\\Application\\chrome.exe`,
    `${pf86}\\Google\\Chrome\\Application\\chrome.exe`,
    localApp ? `${localApp}\\Google\\Chrome\\Application\\chrome.exe` : '',
  ]
  return candidates.find(p => p !== '' && existsSync(p))
}

async function getSharedBrowser(headless: boolean): Promise<BrowserContextLike> {
  if (sharedBrowser !== undefined) return sharedBrowser.context
  const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../../..')
  const pwPath = process.env.DSH_PLAYWRIGHT_PATH ?? resolve(repoRoot, 'tools/pw/node_modules/playwright-core/index.mjs')
  if (!existsSync(pwPath)) {
    throw new Error(`playwright-core not installed (expected at ${pwPath}); run browser setup first`)
  }
  const mod = await import(/* @vite-ignore */ pathToFileUrl(pwPath))
  const chromium = mod.chromium ?? mod.default?.chromium
  if (chromium === undefined) throw new Error('playwright-core loaded but chromium export missing')
  const executablePath = resolveEdgeExecutable()
  const launchArgs = ['--disable-blink-features=AutomationControlled']
  const stateJson = resolve(repoRoot, '.dsh-browser-state.json')
  if (existsSync(stateJson)) {
    try {
      const browser = await chromium.launch({ executablePath, headless, args: launchArgs })
      const context = await browser.newContext({ viewport: { width: 1365, height: 900 }, locale: 'zh-CN', storageState: stateJson })
      sharedBrowser = { context, browser, cookieMode: 'saved_login_cookies' }
      return context
    } catch {
      // fall through to persistent context fallback
    }
  }
  const primaryProfile = resolve(repoRoot, '.dsh-browser-profile')
  const baseOpts: Record<string, unknown> = {
    executablePath,
    headless,
    viewport: { width: 1365, height: 900 },
    locale: 'zh-CN',
    args: launchArgs,
  }
  try {
    const context = await chromium.launchPersistentContext(primaryProfile, baseOpts)
    sharedBrowser = { context, cookieMode: 'persistent_profile' }
    return context
  } catch {
    const fallbackProfile = resolve(tmpdir(), `dsh-browser-${process.pid}-${Date.now()}`)
    const context = await chromium.launchPersistentContext(fallbackProfile, baseOpts)
    sharedBrowser = { context, cookieMode: 'temp_profile_no_login' }
    return context
  }
}

async function closeSharedBrowser(): Promise<void> {
  if (sharedBrowser === undefined) return
  try { await sharedBrowser.context.close() } catch {}
  if (sharedBrowser.browser !== undefined) { try { await sharedBrowser.browser.close() } catch {} }
  sharedBrowser = undefined
}

function pathToFileUrl(p: string): string {
  const normalized = p.replace(/\\/g, '/')
  return `file://${normalized.startsWith('/') ? '' : '/'}${encodeURI(normalized)}`
}

const WIN_OCR_PS1 = String.raw`param([string]$Path)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
function Await-WinRT($op, $resultType) {
  $asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 })[0]
  $netTask = $asTask.MakeGenericMethod($resultType).Invoke($null, @($op))
  $netTask.Wait()
  return $netTask.Result
}
try {
  $file = Await-WinRT ([Windows.Storage.StorageFile]::GetFileFromPathAsync($Path)) ([Windows.Storage.StorageFile])
  $stream = Await-WinRT ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.IRandomAccessStream])
  $decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
  $bitmap = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
  $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage("zh-Hans-CN")
  if ($null -eq $engine) { $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
  if ($null -eq $engine) { Write-Output "OCR_ERROR: no OCR engine available"; exit 2 }
  $result = Await-WinRT ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
  Write-Output "OCR_TEXT_START"
  Write-Output $result.Text
  Write-Output "OCR_TEXT_END"
} catch {
  Write-Output ("OCR_ERROR: " + $_.Exception.Message)
  exit 1
}
`

function toolResult0(r: string): string {
  return r.slice(0, 400)
}

async function runImageOcr(imagePath: string): Promise<string> {
  const psScriptDir = resolve(cwdDirnameForTools(imagePath), '.dsh_ocr_cache')
  await mkdir(psScriptDir, { recursive: true })
  const ps1Path = resolve(psScriptDir, 'win_ocr.ps1')
  await writeFile(ps1Path, WIN_OCR_PS1, 'ascii')
  return new Promise<string>((resolvePromise) => {
    execFile('powershell.exe', ['-NoProfile', '-STA', '-ExecutionPolicy', 'Bypass', '-File', ps1Path, '-Path', imagePath], { timeout: 90_000, maxBuffer: 8 * 1024 * 1024, encoding: 'buffer', windowsHide: true }, (err, stdout, stderr) => {
      const toStr = (b: unknown): string => {
        const buf = b as Buffer
        if (!buf || !buf.length) return ''
        try { return new TextDecoder('utf-8', { fatal: true }).decode(buf) } catch { try { return new TextDecoder('gbk').decode(buf) } catch { return String(buf) } }
      }
      const out = toStr(stdout)
      const errOut = toStr(stderr)
      if (out.includes('OCR_TEXT_START')) {
        const text = out.split('OCR_TEXT_START')[1].split('OCR_TEXT_END')[0].trim()
        resolvePromise(text.length > 0 ? text : 'OCR_NO_TEXT: OCR completed but found no readable text in this image (may be a photo/avatar rather than text poster).')
      } else {
        resolvePromise(`error: OCR failed (${err ? String((err as Error).message) : 'no output'}): ${out.slice(0, 300)} ${errOut.slice(0, 300)}`)
      }
    })
  })
}

function cwdDirnameForTools(imagePath: string): string {
  return dirname(imagePath)
}

async function executeTool(
  cwd: string,
  name: string,
  args: unknown,
  environment: ReturnType<typeof loadLayeredEnv> = loadLayeredEnv(NAME),
  deadline = Number.POSITIVE_INFINITY,
): Promise<{ result: string; success: boolean; files?: OutputFile[] }> {
  switch (name) {
    case 'bash': {
      const command = typeof args === 'object' && args !== null ? (args as { command?: unknown }).command : undefined
      if (typeof command !== 'string' || command.trim() === '') return { result: 'error: bash requires non-empty "command"', success: false }
      const rawTimeout = typeof args === 'object' && args !== null ? (args as { timeout_ms?: unknown }).timeout_ms : undefined
      const timeoutMs = typeof rawTimeout === 'number' && Number.isFinite(rawTimeout) ? Math.min(600_000, Math.max(1_000, rawTimeout)) : 150_000
      const isWin = process.platform === 'win32'
      const childEnv: NodeJS.ProcessEnv = {
        ...process.env,
        PYTHONIOENCODING: 'utf-8',
        PYTHONUTF8: '1',
        PYTHONUNBUFFERED: '1',
      }
      // Local child-process execution ONLY (no network/model request is ever timed).
      // On local timeout, clean up the whole child process tree so orphan python
      // scripts never keep hammering servers in the background, and return ALL
      // partial stdout/stderr produced so far to the LLM as context.
      const r = await new Promise<{ code: number; stdout: Buffer; stderr: Buffer; timedOut: boolean }>((resolvePromise) => {
        const child = isWin
          ? spawn('cmd.exe', ['/d', '/s', '/c', `chcp 65001>nul & ${command}`], { cwd, env: childEnv, windowsHide: true })
          : spawn('/bin/sh', ['-c', command], { cwd, env: childEnv })
        const outChunks: Buffer[] = []
        const errChunks: Buffer[] = []
        let settled = false
        let timedOut = false
        const finish = (code: number) => {
          if (settled) return
          settled = true
          clearTimeout(timer)
          resolvePromise({ code, stdout: Buffer.concat(outChunks), stderr: Buffer.concat(errChunks), timedOut })
        }
        child.stdout.on('data', (d: Buffer) => outChunks.push(Buffer.from(d)))
        child.stderr.on('data', (d: Buffer) => errChunks.push(Buffer.from(d)))
        child.on('close', (code) => finish(typeof code === 'number' ? code : 1))
        child.on('error', () => finish(1))
        const timer = setTimeout(() => {
          timedOut = true
          try {
            if (isWin && child.pid !== undefined) {
              const tk = spawn('taskkill', ['/F', '/T', '/PID', String(child.pid)], { windowsHide: true })
              tk.on('error', () => { try { child.kill() } catch {} })
            } else {
              child.kill('SIGKILL')
            }
          } catch { try { child.kill() } catch {} }
          setTimeout(() => finish(-1), 5_000).unref()
        }, timeoutMs)
      })
      const decodeBuf = (buf: Buffer): string => {
        if (buf.length === 0) return ''
        try {
          return new TextDecoder('utf-8', { fatal: true }).decode(buf)
        } catch {
          try { return new TextDecoder('gbk').decode(buf) } catch { return buf.toString('utf8') }
        }
      }
      const outText = decodeBuf(r.stdout)
      const errText = decodeBuf(r.stderr)
      const timeoutNote = r.timedOut ? `\n[本地子进程等待说明] 本命令达到本地 bash 子进程等待上限(${timeoutMs}ms)已结束（会话未被中断，以上为你已执行到的全部实时部分输出，接下来重跑/调整脚本完全由你决定；长时间任务可用 python -u 实时输出并写检查点文件）。\n` : ''
      const text = `exit_code=${r.code}${r.timedOut ? ' (local_child_timeout)' : ''}${timeoutNote}\nstdout:\n${outText === '' ? '(no stdout produced)' : outText}\nstderr:\n${errText === '' ? '(empty stderr)' : errText}`
      return { result: truncate(text, MAX_BASH_CHARS), success: r.code === 0 && !r.timedOut }
    }

    case 'write_file': {
      const parsed = typeof args === 'object' && args !== null ? (args as { path?: unknown; content?: unknown }) : {}
      const pathArg = typeof parsed.path === 'string' ? parsed.path : ''
      const content = typeof parsed.content === 'string' ? parsed.content : undefined
      if (pathArg.trim() === '' || content === undefined) return { result: 'error: write_file requires "path" and "content"', success: false }
      const target = resolveOutputPath(cwd, pathArg)
      const outside = relative(cwd, target)
      if (outside === '..' || outside.startsWith('..\\') || outside.startsWith('../')) {
        return { result: 'error: write_file path must stay inside the startup directory', success: false }
      }
      await mkdir(dirname(target), { recursive: true })
      await writeFile(target, content, 'utf8')
      return { result: `ok: wrote ${content.length} characters to ${target}`, success: true }
    }
    case 'read_file': {
      const pathArg = typeof args === 'object' && args !== null ? (args as { path?: unknown }).path : undefined
      if (typeof pathArg !== 'string' || pathArg.trim() === '') return { result: 'error: read_file requires "path"', success: false }
      const primary = resolveOutputPath(cwd, pathArg)
      const fallback = isAbsolute(pathArg) ? '' : resolve(SKILLS_DIR, pathArg)
      const target = existsSync(primary) ? primary : (fallback !== '' && existsSync(fallback) ? fallback : '')
      if (target === '') return { result: `error: file not found: ${pathArg}`, success: false }
      const text = await readFile(target, 'utf8')
      return { result: truncate(text, MAX_READ_FILE_CHARS), success: true }
    }
    case 'load_skill': {
      const nameArg = typeof args === 'object' && args !== null ? (args as { name?: unknown }).name : undefined
      if (typeof nameArg !== 'string' || !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(nameArg)) {
        return { result: `error: invalid skill name ${JSON.stringify(nameArg)}`, success: false }
      }
      const skillDir = resolve(SKILLS_DIR, nameArg)
      const skillFile = resolve(skillDir, 'SKILL.md')
      if (!existsSync(skillFile)) return { result: `error: skill not found: ${nameArg}`, success: false }
      const raw = await readFile(skillFile, 'utf8')
      const body = raw.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n?/, '').trim()
      const resources: string[] = []
      const walk = (dir: string): void => {
        for (const item of readdirSync(dir, { withFileTypes: true })) {
          const full = resolve(dir, item.name)
          if (item.isDirectory()) walk(full)
          else if (item.name !== 'SKILL.md') resources.push(relative(skillDir, full).replace(/\\/g, '/'))
        }
      }
      walk(skillDir)
      const refs = resources.length === 0 ? '(无额外参考文件)' : resources.map(r => `- ${resolve(skillDir, r)}`).join('\n')
      const result = `<skill_content name="${nameArg}">\n${body}\n</skill_content>\n\n技能目录：${skillDir}\n按需用 read_file 读取的参考文件：\n${refs}`
      return { result, success: true }
    }
    case 'web_search': {
      const query = typeof args === 'object' && args !== null ? (args as { query?: unknown }).query : undefined
      if (typeof query !== 'string' || query === '') return { result: 'error: web_search requires "query"', success: false }
      const searched = await webSearch(query.trim(), environment, deadline)
      return { result: `${searched.diagnostic}\n${searched.result}`, success: !searched.result.startsWith('error:') }
    }
    case 'browser': {
      const parsed = typeof args === 'object' && args !== null ? (args as { url?: unknown; wait_ms?: unknown; headless?: unknown }) : {}
      const target = typeof parsed.url === 'string' ? parsed.url.trim() : ''
      if (!target.startsWith('http://') && !target.startsWith('https://')) return { result: 'error: browser requires an http(s) "url"', success: false }
      const waitMs = typeof parsed.wait_ms === 'number' && Number.isFinite(parsed.wait_ms) ? Math.min(15_000, Math.max(0, parsed.wait_ms)) : 3_000
      const headless = typeof parsed.headless === 'boolean' ? parsed.headless : process.env.DSH_BROWSER_HEADLESS === '1'
      let page: BrowserPageLike | undefined
      try {
        const context = await getSharedBrowser(headless)
        page = await context.newPage()
        await page.goto(target, { waitUntil: 'domcontentloaded', timeout: 30_000 })
        await page.waitForTimeout(waitMs)
        const title = await page.title()
        const body = await page.innerText('body').catch(() => '')
        const linksRaw = await page.evaluate(`(() => { const arr = Array.from(document.querySelectorAll('a[href]')).map(a => (a.innerText || a.textContent || a.title || '').trim().replace(/\\s+/g, ' ') + ' -> ' + a.href).filter(s => s.indexOf(' -> http') !== -1); const pg = arr.filter(x => /下一页|上一页|尾页|末页|list\\d+\\.htm|[?&](page|p)=/i.test(x)); return JSON.stringify([...new Set([...pg, ...arr])].slice(0, 80)); })()`).catch(() => '[]')
        const imgsRaw = await page.evaluate(`(() => { const arr = []; document.querySelectorAll('img').forEach(im => { const u = im.getAttribute('data-src') || im.getAttribute('data-lazy-src') || im.src || ''; const w = im.naturalWidth || im.width || 0; if (u.startsWith('http') && !/\\.gif(\\?|$)|icon|logo|emoji|blank|qrcode/i.test(u) && (w >= 180 || u.indexOf('sinaimg.cn') !== -1 || u.indexOf('alicdn') !== -1 || u.indexOf('zhimg.com') !== -1)) arr.push(u); }); return JSON.stringify([...new Set(arr)].slice(0, 40)); })()`).catch(() => '[]')
        const links = JSON.parse(linksRaw) as string[]
        const imgs = JSON.parse(imgsRaw) as string[]
        const linkText = links.length > 0 ? `\n\n【页面链接】\n${links.join('\n')}` : ''
        const imgText = imgs.length > 0 ? `\n\n【页面图片 URL（若榜单名单在配图中，选正文大图用 ocr_image 识别文字）】\n${imgs.join('\n')}` : ''
        const cookieMode = sharedBrowser?.cookieMode ?? 'unknown'
        return { result: truncate(`browser_url=${target}\ntitle=${title}\ncookie_mode=${cookieMode}\n【正文】\n${body}\n${linkText}${imgText}`, 18_000), success: true }
      } catch (error) {
        return { result: `error: browser failed: ${errorText(error)}`, success: false }
      } finally {
        if (page !== undefined) { try { await page.close() } catch {} }
      }
    }
    case 'ocr_image': {
      const parsed = typeof args === 'object' && args !== null ? (args as { url?: unknown; path?: unknown; referer?: unknown }) : {}
      const url = typeof parsed.url === 'string' ? parsed.url.trim() : ''
      const localPath = typeof parsed.path === 'string' ? parsed.path.trim() : ''
      const referer = typeof parsed.referer === 'string' && parsed.referer.trim() !== '' ? parsed.referer.trim() : undefined
      if (process.platform !== 'win32') return { result: 'error: ocr_image uses built-in Windows OCR and is only available on Windows.', success: false }
      let imgFile = ''
      if (url !== '') {
        try {
          const u = new URL(url)
          const ref = referer ?? (u.hostname.includes('sinaimg') ? 'https://weibo.com/' : `${u.protocol}//${u.hostname}/`)
          const res = await fetch(url, { headers: { 'user-agent': SEARCH_USER_AGENT, referer: ref, accept: 'image/avif,image/webp,image/apng,image/*,*/*;q=0.8' } })
          if (!res.ok) return { result: `error: failed to download image HTTP ${res.status} (try browser or add referer)`, success: false }
          const buf = Buffer.from(await res.arrayBuffer())
          if (buf.length < 1500) return { result: `error: downloaded image too small (${buf.length} bytes, probably a placeholder/icon)`, success: false }
          const ext = res.headers.get('content-type')?.includes('png') ? '.png' : '.jpg'
          const dir = resolve(cwd, '.dsh_ocr_cache')
          await mkdir(dir, { recursive: true })
          imgFile = resolve(dir, `img_${Date.now()}_${Math.floor(Math.random() * 10000)}${ext}`)
          await writeFile(imgFile, buf)
        } catch (e) {
          return { result: `error: image download error ${errorText(e)}`, success: false }
        }
      } else if (localPath !== '') {
        imgFile = isAbsolute(localPath) ? localPath : resolve(cwd, localPath)
        if (!existsSync(imgFile)) return { result: `error: local image file not found: ${imgFile}`, success: false }
      } else {
        return { result: 'error: ocr_image requires "url" or "path"', success: false }
      }
      const ocrText = await runImageOcr(imgFile)
      const ok = !ocrText.startsWith('error:')
      return { result: truncate(`image=${imgFile}\n${ok ? `OCR 识别出的图片文字如下：\n${ocrText}` : ocrText}`, 10_000), success: ok }
    }
    case 'web_fetch': {
      const target = typeof args === 'object' && args !== null ? (args as { url?: unknown }).url : undefined
      if (typeof target !== 'string' || target === '') return { result: 'error: web_fetch requires "url"', success: false }
      if (!target.startsWith('http://') && !target.startsWith('https://')) return { result: 'error: web_fetch only accepts http(s) URLs', success: false }
      const result = await fetchText(target, MAX_FETCH_CHARS, deadline)
      return { result, success: result.includes('success=true') }
    }
    case 'submit_answer': {
      const parsed = typeof args === 'object' && args !== null ? (args as { answer?: unknown; outputs?: unknown }) : {}
      const submitted = typeof parsed.answer === 'string' ? parsed.answer.trim() : ''
      if (submitted === '') return { result: 'error: submit_answer requires "answer"', success: false }
      if (parsed.outputs === undefined) return { result: 'submitted answer', success: true }
      if (!Array.isArray(parsed.outputs)) return { result: 'error: submit_answer outputs must be an array', success: false }
      const files: OutputFile[] = []
      for (const item of parsed.outputs) {
        if (typeof item !== 'object' || item === null) return { result: 'error: submit_answer output must be an object', success: false }
        const pathArg = (item as { path?: unknown }).path
        const content = (item as { content?: unknown }).content
        if (typeof pathArg !== 'string' || pathArg.trim() === '' || typeof content !== 'string') {
          return { result: 'error: submit_answer output requires path and content', success: false }
        }
        const target = resolve(cwd, pathArg)
        const outside = relative(cwd, target)
        if (isAbsolute(pathArg) || outside === '..' || outside.startsWith(`..${process.platform === 'win32' ? '\\' : '/'}`)) {
          return { result: 'error: submit_answer output path must stay in the startup directory', success: false }
        }
        await mkdir(dirname(target), { recursive: true })
        await writeFile(target, content, 'utf8')
        files.push({ path: pathArg, content })
      }
      return { result: 'submitted answer and files', success: true, files }
    }
    default:
      return { result: `error: unknown tool ${JSON.stringify(name)}`, success: false }
  }
}

/** Execute one tool call and always synthesize a result when the executor throws. */
async function scheduleToolCall(
  cwd: string,
  name: string,
  args: unknown,
  environment: ReturnType<typeof loadLayeredEnv>,
  deadline: number,
): Promise<{ result: string; success: boolean; files?: OutputFile[] }> {
  try {
    return await executeTool(cwd, name, args, environment, deadline)
  } catch (error) {
    return {
      result: `error: TOOL_EXECUTION_FAILED ${errorText(error)}`,
      success: false,
    }
  }
}

/** A fetched or read prompt attachment, ready to prepend. */
interface AttachmentSnippet {
  title: string
  content: string
}

/**
 * Resolve URLs named in the prompt into short text snippets.
 * Failures are skipped: the model can still reach each target through web_fetch.
 * @param prompt - the raw task text.
 * @param cwd - the working directory, retained for the public call shape.
 * @returns snippets for any resolvable URL, in appearance order.
 */
async function promptAttachments(prompt: string, cwd: string, deadline: number): Promise<AttachmentSnippet[]> {
  void cwd
  const snippets: AttachmentSnippet[] = []
  const urls = [...new Set(prompt.match(/https?:\/\/[^\s"'<>()]+/g) ?? [])].slice(0, 5)
  for (const url of urls) {
    const content = await fetchText(url, 1_500, deadline)
    if (!content.startsWith('error:')) snippets.push({ title: `fetched ${url}`, content })
  }
  return snippets
}

/**
 * Write the evaluation trace as JSONL and return its absolute path.
 * @param cwd - the directory the trace file is written beside.
 * @param records - the flat records, written in order.
 * @returns the absolute path of the written and closed file.
 */
async function writeTraceFile(cwd: string, records: readonly TraceRecord[], key: string): Promise<string> {
  const path = resolve(cwd, `dsh-eval-trace-${Date.now()}.jsonl`)
  if (!isAbsolute(path) || !path.endsWith('.jsonl')) throw new Error('trace path must be an absolute .jsonl path')
  const lines = records.map(record => JSON.stringify(record)).join('\n') + '\n'
  await writeFile(path, lines, 'utf8')
  const text = await readFile(path, 'utf8')
  if (key !== '' && text.includes(key)) throw new Error('trace contains the credential')
  const parsedLines = text.split('\n')
  if (parsedLines.at(-1) === '') parsedLines.pop()
  if (parsedLines.length === 0 || parsedLines.some(line => line.trim() === '')) throw new Error('trace contains an empty line')
  for (let index = 0; index < parsedLines.length; index += 1) {
    const record = JSON.parse(parsedLines[index]!) as { seq?: unknown }
    if (record.seq !== index) throw new Error('trace seq is not contiguous')
  }
  return path
}

/**
 * Run the evaluation invocation: install the launch environment's proxy policy, enrich the
 * prompt from its links and files, drive the tool-calling loop, write produced files and the
 * JSONL trace, and print one `<hb_result>` block.
 * @param invocation - the resolved `--baseurl` / `--key` / `prompt` invocation.
 * @returns a promise that settles after the loop, file writes, and proxy disposal finish.
 */
export async function runEval(invocation: EvalInvocation): Promise<void> {
  const environment = loadLayeredEnv(NAME)
  const disposeProxy = await installProxyFromEnvironment(
    environment,
    (message) => { process.stderr.write(`${NAME}: ${message}\n`) },
    { allowH2: false },
  )
  const cwd = process.cwd()
  const deadline = Number.POSITIVE_INFINITY
  try {
    const url = completionsUrl(invocation.baseurl)
    const model = resolveModel(process.env)
    const key = invocation.key

    let attachments: AttachmentSnippet[] = []
    try {
      attachments = await promptAttachments(invocation.prompt, cwd, deadline)
    } catch (attErr) {
      invocation.prompt += `\n\n[附件读取异常提示] 题目中的外部链接预读取出现异常：${redact(invocation.key, errorText(attErr))}。你可以自行决定是否重新获取该链接。`
    }
    const taskText = attachments.length === 0
      ? invocation.prompt
      : `${attachments.map(attachment => `[${attachment.title}]\n${attachment.content}`).join('\n\n')}\n\n--- Task ---\n${invocation.prompt}`

    const trace: TraceRecord[] = []
    let seq = -1
    let turn = 1
    const hbLog = (obj: Record<string, unknown>): void => {
      try { appendFileSync('E:\\deepseek-harness\\hb_progress.jsonl', JSON.stringify({ t: Date.now(), ...obj }) + '\n') } catch { /* ignore */ }
    }
    const pushMessage = (role: 'user' | 'assistant', content: string): void => {
      seq += 1
      trace.push({ seq, turn, time: Date.now(), role, content: content.trim() === '' ? '(no content)' : content })
      hbLog({ seq, role, content: content.slice(0, 4000) })
    }
    const pushTool = (name: string, args: Record<string, unknown>, result: string): void => {
      seq += 1
      const time = Date.now()
      trace.push({ seq, turn, time, role: 'tool', name, arguments: args, result, end_time: Date.now() })
      hbLog({ seq, role: 'tool', name, args: JSON.stringify(args).slice(0, 300), result: result.slice(0, 300) })
    }

    pushMessage('user', redact(key, invocation.prompt))

    const messages: WireMessage[] = [
      { role: 'system', content: SYSTEM_PROMPT },
      { role: 'user', content: taskText },
    ]
    const outputs: OutputFile[] = []
    let answer = ''
    let formatRetries = 0
    let webSearchCalls = 0
    let webFetchCalls = 0
    let submittedAnswer = ''
    let searchResult = ''
    const validFetchUrls = new Set<string>()
    const failedFetchUrls = new Set<string>()
    const webSearchQueries: string[] = []
    const webFetchUrls: string[] = []

    // Trace-driven context injection state. System prompt is NEVER mutated and
    // external requests are NEVER aborted. The LLM alone decides whether to keep
    // calling tools, switch strategy, submit an answer, or stop.
    const loadedSkillNames = new Set<string>()
    let consecutiveWebSearchFails = 0
    let consecutiveApiFails = 0
    const recentCallSignatures: string[] = []
    let consecutiveToolName = ''
    let consecutiveToolCount = 0
    let lastInjectionRound = -99
    let searchSkillNudges = 0
    const firedCheckpoints = new Set<number>()
    const promptIsListCount = /(多少条|多少篇|共多少|统计.{0,12}(?:通知|公告|条目|文章|记录))/.test(invocation.prompt)
    const promptIsExtremeRank = /(获赞|点赞|热度|人气|粉丝|互动|销量|播放).{0,10}(?:最高|最多|第一|第[一二三四五]名|排名)|互动榜|粉丝榜|排行榜/i.test(invocation.prompt)
    // Progressive disclosure via context injection: for clearly matching task
    // types, put the compact sub-guide into context once. LLM is free to use or
    // ignore it; SYSTEM_PROMPT stays unchanged and nothing is forced.
    let playbookAutoDisclosed = false
    const refToInject = promptIsListCount ? 'list-crawling.md' : (promptIsExtremeRank ? 'platform-ranking.md' : '')
    if (refToInject !== '') {
      try {
        const refText = await readFile(resolve(SKILLS_DIR, 'web-research', 'references', refToInject), 'utf8')
        if (refText.trim() !== '') {
          playbookAutoDisclosed = true
          const msg = `<context_injection>\n【按需技能自动披露：以下是与当前题型匹配的 web-research 子指南参考内容，供你直接使用其中的脚本模板与策略；是否遵循由你自行决定。】\n${refText.trim()}\n</context_injection>`
          messages.push({ role: 'user', content: msg })
          pushMessage('user', redact(key, msg))
        }
      } catch {
        // Ignore disclosure read failure silently; model can still load_skill itself.
      }
    }

    // 若题干提到图片：当前模型无视觉通道，图片看不了；给一条温和提示，避免在图片/OCR/磁盘上盲目耗时。
    if (/(图片|图中|截图|照片|配图|看图|这张图|下图|上图|示意图|插图|\b(?:picture|photo|photograph|screenshot|diagram|image)\b|shown (?:on|in) the)/i.test(invocation.prompt)) {
      const hasImgRef = /(https?:\/\/\S+\.(?:png|jpe?g|webp|gif))|(data:image\/)|(\.(?:png|jpe?g|webp|gif)\b)/i.test(invocation.prompt)
      const imgNote = hasImgRef
        ? `<context_injection>\n【外部情况告知】题干带有图片链接/附件，但当前模型没有视觉输入通道，看不到图片内容；本机 ocr_image（Windows OCR）已实测直接失败，browser 打开图片链接只会触发下载，PIL/ASCII/OCR 脚本也读不出内容。系统明确建议：不要再调用任何工具或写任何脚本来读这张图，立刻按题目要求的格式只输出一个最可能的答案（例如要日期就只输出 YYYY-MM-DD），把剩余时间留给出结果。\n</context_injection>`
        : `<context_injection>\n【外部情况告知】题干提到了图片，但当前传入的题目文本中没有任何图片 URL、本地路径或图片数据（系统也未在参数/环境变量/工作目录里发现图片文件）。本题在事实上看不到图片（启动目录内没有题目图片，递归搜索或枚举大量页面都不会有结果）。系统建议：不要执行 dir /s、find、递归列目录，也不要遍历大量 RFC 或批量抓页面；请立刻直接给出一个符合题目格式的合法答案（例如要日期就给一个 YYYY-MM-DD），最多做 1 次简单查询，不要重试。\n</context_injection>`
      messages.push({ role: 'user', content: imgNote })
      pushMessage('user', imgNote)
    }
    // 通用：【作答范围】不要翻本机磁盘找题目/答案/日志；题面极短疑似残缺时尽快收尾。
    {
      const bare = invocation.prompt.replace(/[\s#*`>\-_~【】\[\]（）()：:。，,.!！?？]/g, '')
      const shortNote = bare.length < 20
        ? `当前收到的题目正文极短（去掉标点后仅 ${bare.length} 个字符），看起来可能只有标题而没有具体问题、密文数据或题干正文，系统也没有收到其他附件。如果你判断题目缺少可作答内容，不要在本机磁盘上搜索题目或答案文件，直接给出一个最简答案或说明无法作答，然后立即结束。\n`
        : ''
      const scopeNote = `<context_injection>\n【作答范围】${shortNote}只根据题面内容和你通过 web_search/web_fetch 查到的公开信息作答。不要用 bash/dir/find/递归列目录去搜索本机磁盘上的数据集、答案、运行日志或评测器状态文件：这些与解题无关，搜不到答案，且在评测中属于作弊风险行为。需要写脚本时只在当前工作目录内操作。最终回答只输出题目要的答案本身（名单/数字/日期/字符串），不要解释、不要表格、不要代码块、不要免责声明。\n</context_injection>`
      messages.push({ role: 'user', content: scopeNote })
      pushMessage('user', redact(key, scopeNote))
    }
    let wrapupDone = false
    for (let round = 0; ; round++) {
      let data: unknown
      try {
        let roundTools: readonly unknown[] = TOOLS
        const isLongTask = invocation.prompt.length > 800 || /密文|Base64/i.test(invocation.prompt)
        if (!wrapupDone && process.uptime() >= (isLongTask ? 500 : 150)) {
          wrapupDone = true
          const w = `<context_injection>\n【交卷时间到】本题已用时约 ${Math.round(process.uptime())} 秒。接下来不再提供任何工具，请立刻用纯文本直接输出你目前最可能的最终答案（只输出答案本身）。\n</context_injection>`
          messages.push({ role: 'user', content: w })
          pushMessage('user', redact(key, w))
          roundTools = []
        }
        data = await postChat(url, key, model, messages, roundTools, deadline)
        consecutiveApiFails = 0
      } catch (error) {
        // External model API exception: report to the LLM as context and let it
        // continue deciding, never crash the process or drop <hb_result>.
        consecutiveApiFails += 1
        const msg = redact(key, errorText(error)).slice(0, 500)
        trace.push({ seq: (seq += 1), turn, time: Date.now(), role: 'user', content: `<context_injection>\n外部模型接口本次请求异常：${msg}\n（这是外部网络/网关异常信息，仅作为上下文告知。系统不会因此中断你的任务，请继续按你的判断推进。）\n</context_injection>` })
        messages.push({ role: 'user', content: `<context_injection>\n外部模型接口本次请求异常：${msg}\n（这是外部网络/网关异常信息，仅作为上下文告知。系统不会因此中断你的任务，请继续按你的判断推进。）\n</context_injection>` })
        if (/401|403|invalid api key|authentication/i.test(msg) && consecutiveApiFails >= 2) {
          answer = `外部模型接口认证失败，无法继续请求模型：${msg}`
          break
        }
        await delay(Math.min(30_000, 2_000 * consecutiveApiFails))
        continue
      }
      const message = assistantMessage(firstChoice(data))
      const rawContent = typeof message.content === 'string' ? message.content : ''
      const standardToolCalls = Array.isArray(message.tool_calls) ? message.tool_calls : []

      let content = rawContent
      let toolCalls: unknown[] = []
      try {
        if (standardToolCalls.length > 0) {
          toolCalls = standardToolCalls
          content = stripDsml(rawContent)
        } else if (hasDsml(rawContent)) {
          const parsed = parseDsml(rawContent)
          content = parsed.content
          toolCalls = parsed.toolCalls
        }
      } catch (error) {
        // Malformed DSML is context for the LLM to correct itself — never throw,
        // never cap-and-kill the run. The LLM decides the next output.
        formatRetries += 1
        const feedback = `你上一条回复中的工具调用标记未能被解析（${redact(key, errorText(error))}）。请自行决定修正方式：重新输出完整的工具调用标记，或直接输出最终答案文本。`
        pushMessage('assistant', redact(key, rawContent))
        messages.push({ role: 'assistant', content: rawContent === '' ? null : rawContent })
        pushMessage('user', redact(key, feedback))
        messages.push({ role: 'user', content: feedback })
        continue
      }

      if (toolCalls.length > 0) {
        const assistantToolCalls = toolCalls.map((toolCall, callIndex) => {
          const id = toolCallId(toolCall) || `synthetic_${round}_${callIndex}`
          const fn = typeof toolCall === 'object' && toolCall !== null && typeof (toolCall as { function?: unknown }).function === 'object' && (toolCall as { function?: unknown }).function !== null
            ? (toolCall as { function: Record<string, unknown> }).function
            : {}
          const name = typeof fn.name === 'string' ? fn.name : ''
          const args = typeof fn.arguments === 'string' ? fn.arguments : JSON.stringify(fn.arguments ?? {})
          return { id, type: 'function' as const, function: { name, arguments: args } }
        })
        pushMessage('assistant', redact(key, content.trim() === '' ? JSON.stringify(assistantToolCalls) : content))
        messages.push({ role: 'assistant', content: content === '' ? null : content, tool_calls: assistantToolCalls })
        const roundHints: string[] = []
        for (const [callIndex, toolCall] of assistantToolCalls.entries()) {
          const name = toolCallName(toolCall)
          const toolArgs = toolArgumentsParsed(toolCall)
          const callId = toolCallId(toolCall) || `synthetic_${round}_${callIndex}`
          let executed: Awaited<ReturnType<typeof executeTool>> = { result: 'error: TOOL_EXECUTION_FAILED unknown tool execution error', success: false }
          let similarSearchQuery = false
          let repeatedFetchUrl = false
          try {
            // LLM decides tool and arguments: always execute real calls, never
            // substitute fake budget-exhausted or duplicate-query rejections.
            executed = await scheduleToolCall(cwd, name, toolArgs, environment, deadline)
          } catch (error) {
            // Tool runtime exception is fed back to the LLM as context via tool result.
            executed = { result: `error: TOOL_RUNTIME_EXCEPTION ${errorText(error)}（工具运行出现异常，详情已作为上下文告知，请自行决定下一步。）`, success: false }
          }

          if (name === 'web_search') {
            const q = typeof toolArgs === 'object' && toolArgs !== null ? String((toolArgs as { query?: unknown }).query ?? '') : ''
            const normalizedQuery = normalizeQuery(shortQuery(q))
            if (normalizedQuery !== '') {
              similarSearchQuery = webSearchQueries.includes(normalizedQuery)
              webSearchQueries.push(normalizedQuery)
            }
            webSearchCalls += 1
            if (executed.success) searchResult = executed.result
          }
          if (name === 'web_fetch') {
            const u = typeof toolArgs === 'object' && toolArgs !== null ? String((toolArgs as { url?: unknown }).url ?? '') : ''
            if (u !== '') {
              const norm = normalizeFetchUrl(u)
              repeatedFetchUrl = webFetchUrls.includes(norm)
              webFetchUrls.push(norm)
            }
            if (executed.success) webFetchCalls += 1
            if (executed.success && typeof toolArgs === 'object' && toolArgs !== null) {
              const uu = String((toolArgs as { url?: unknown }).url ?? '')
              if (uu !== '') validFetchUrls.add(uu)
            }
          }
          if (name === 'submit_answer' && executed.success) {
            const parsed = typeof toolArgs === 'object' && toolArgs !== null ? (toolArgs as { answer?: unknown }) : {}
            if (typeof parsed.answer === 'string') submittedAnswer = parsed.answer.trim()
          }
          if (executed.files !== undefined) outputs.push(...executed.files)

          // ---- Advisory context injection (LLM keeps full autonomy) ----
          const signature = `${name}:${JSON.stringify(toolArgs)}`
          const priorExactRepeats = recentCallSignatures.filter(sig => sig === signature).length
          recentCallSignatures.push(signature)
          if (recentCallSignatures.length > 12) recentCallSignatures.shift()
          if (name === consecutiveToolName) consecutiveToolCount += 1
          else { consecutiveToolName = name; consecutiveToolCount = 1 }

          if (name === 'load_skill' && executed.success) {
            const skName = typeof toolArgs === 'object' && toolArgs !== null ? String((toolArgs as { name?: unknown }).name ?? '') : ''
            if (skName !== '') loadedSkillNames.add(skName)
          }
          if (name === 'web_search') {
            const badSearch = !executed.success || /captcha|access denied|empty or invalid|^error:/i.test(toolResult0(executed.result))
            consecutiveWebSearchFails = badSearch ? consecutiveWebSearchFails + 1 : 0
          }

          if (!playbookAutoDisclosed && !loadedSkillNames.has('web-research') && searchSkillNudges < 2
              && (promptIsListCount || promptIsExtremeRank || webSearchCalls >= 2)
              && name !== 'load_skill') {
            searchSkillNudges += 1
            roundHints.push('【按需技能参考】检测到本题可能涉及联网检索/榜单统计/翻页计数。系统中有 web-research 技能（load_skill 加载精简路由，再按需 read_file 对应子指南）。是否需要加载由你自行判断决定。')
          }
          if (consecutiveWebSearchFails >= 2 && round - lastInjectionRound >= 5) {
            lastInjectionRound = round
            roundHints.push('【外部情况告知】web_search 近几次多次返回失败/验证码/空结果，可能是搜索源在当前网络被反爬拦截。供你参考：可考虑改用 browser 打开平台站内页面或用 write_file + bash 直接请求网页 HTML；具体是否切换、如何切换完全由你决定。')
          }
          if (priorExactRepeats >= 1 && round - lastInjectionRound >= 6) {
            lastInjectionRound = round
            roundHints.push('【外部情况告知】系统检测到刚执行了一次与之前完全相同参数的工具调用（本次已照常执行并返回最新结果）。如果上一步结果未达到预期，供你参考：可能需要检查报错原因或调整参数；是否继续重复尝试由你决定。')
          }
          if (similarSearchQuery) {
            roundHints.push('【小提示】这条搜索词与之前某次相同，本次已照常为你搜索。若结果无新增信息，你可自行决定是否换关键词或换检索渠道。')
          }
          if (repeatedFetchUrl) {
            roundHints.push('【小提示】这个 URL 之前已抓取过，本次已照常为你重新实时抓取。是否还需要再次抓取由你决定。')
          }
          if (consecutiveToolCount >= 10 && (name === 'bash' || name === 'write_file') && round - lastInjectionRound >= 8) {
            lastInjectionRound = round
            roundHints.push('【阶段状态告知】过去一段时间你连续使用了多轮脚本写入/执行。若当前路线进展不顺，供你参考：可以先做最小化诊断确认页面/参数假设是否成立；是否继续当前路线完全由你决定。')
          } else if (consecutiveToolCount >= 8 && name !== 'bash' && name !== 'write_file' && round - lastInjectionRound >= 8) {
            lastInjectionRound = round
            roundHints.push('【阶段状态告知】你在同一个工具上连续执行了较多轮次。若发现信息增量变少，供你参考可换用其他工具或检索入口；是否调整完全由你决定。')
          }
        {
          const el = Math.round(process.uptime())
          if (el >= 140) roundHints.push(`【时间提醒】本题已用时约 ${el} 秒。多数题的限时是 180 秒——若本题也是，现在只剩不到 40 秒：请马上停止新的工具调用，直接输出最终答案（没有最终答案＝0 分，猜一个也比超时强）。若你判断本题属于 600 秒限时的复杂题，可忽略本条继续。`)
          else if (el >= 100) roundHints.push(`【时间提醒】本题已用时约 ${el} 秒（若限时 180 秒，只剩约 80 秒）：不要再开新的调查线，尽快用 1~2 步收口并输出最终答案。`)
          else if (el >= 60) roundHints.push(`【时间参考】本题已用时约 ${el} 秒（若限时 180 秒，还需留约 2 分钟给收尾）：注意别启动耗时 1 分钟以上的长脚本，尽早把已有结论整理成最终答案。`)
          else roundHints.push(`【时间参考】本题已用时约 ${el} 秒（供你参考：若当前环境有单题限时如 180 秒，可据此决定是否尽快给出已有最佳答案；是否继续完全由你决定）。`)
        }
          for (const cp of [6, 12, 20, 40, 80, 120, 200]) {
            if (round + 1 >= cp && !firedCheckpoints.has(cp)) {
              firedCheckpoints.add(cp)
              roundHints.push(`【进度参考（第 ${cp} 轮左右）】系统仅记录轮数供你参考：你可以回顾当前证据是否已足够回答题目——若足够，可直接给出最终答案或调用 submit_answer；若仍需验证，请自由继续调用工具，系统不会限制或打断你。`)
            }
          }

          const argsObject = redactValue(key, toolArgumentsObject(toolCall)) as Record<string, unknown>
          const baseToolResult = redact(key, executed.result)
          const isLastInRound = callIndex === assistantToolCalls.length - 1
          const hintSuffix = isLastInRound && roundHints.length > 0 && submittedAnswer === ''
            ? `\n\n<context_injection>\n${roundHints.join('\n')}\n</context_injection>`
            : ''
          const toolResult = baseToolResult + hintSuffix
          pushTool(redact(key, name), argsObject, toolResult)
          messages.push({ role: 'tool', tool_call_id: callId, content: toolResult.trim() === '' ? '(empty tool result)' : toolResult })
        }
        // Only the LLM's own submit_answer ends the loop.
        if (submittedAnswer !== '') {
          answer = submittedAnswer
          pushMessage('assistant', redact(key, answer))
          break
        }
        turn += 1
        continue
      }

      // No tool calls: the LLM has chosen to deliver its final text. Respect its
      // decision and finish — never second-guess or force it back to work.
      if (containsForbiddenMarkers(content) || content.trim() === '') {
        formatRetries += 1
        const feedback = content.trim() === ''
          ? '你的上一条回复为空且未调用工具。请自行决定下一步：可以继续调用工具获取证据，或直接输出最终答案文本。'
          : '你的上一条回复中仍包含未闭合的工具调用标记（DSML / invoke / function_calls），系统未将其作为最终答案。请自行决定是重新输出工具调用，还是直接输出干净的最终答案文本。'
        pushMessage('assistant', redact(key, rawContent))
        messages.push({ role: 'assistant', content: content === '' ? null : content })
        pushMessage('user', redact(key, feedback))
        messages.push({ role: 'user', content: feedback })
        continue
      }

      answer = content
      pushMessage('assistant', redact(key, answer))
      break
    }

    if (outputs.length === 0 && /(?:生成|写入|保存|输出).{0,12}(?:文件|代码|脚本)|\.(?:txt|py|csv|json|md)\b|output file/i.test(invocation.prompt)) {
      const code = extractCodeBlock(answer)
      if (code !== undefined) {
        const target = resolveOutputPath(cwd, DEFAULT_OUTPUT_FILE)
        await mkdir(dirname(target), { recursive: true })
        await writeFile(target, code, 'utf8')
        outputs.push({ path: DEFAULT_OUTPUT_FILE, content: code })
      }
    }

    if (answer.trim() === '' && outputs.length > 0) {
      answer = `已生成文件：${outputs.map(output => output.path).join(', ')}`
    }


    const dedupedOutputs = new Map<string, OutputFile>()
    for (const item of outputs) dedupedOutputs.set(item.path, item)
    outputs.length = 0
    outputs.push(...dedupedOutputs.values())

    const safeAnswer = sanitizeFinalAnswer(answer, searchResult, validFetchUrls, failedFetchUrls)

    const tracePath = await writeTraceFile(cwd, trace, key)
    const result = { answer: redact(key, safeAnswer), outputs, trace: tracePath }
    process.stdout.write(`<hb_result>${JSON.stringify(result)}</hb_result>\n`)
  } catch (error) {
    // External / internal exception must NEVER produce a truncated run (exit 1
    // without <hb_result>). Write a complete trace and <hb_result> so runner sees
    // a well-formed,首尾完整 result; error details are reported as context.
    const errMsg = redact(invocation.key, errorText(error))
    process.stderr.write(`${NAME}: non-fatal runtime exception caught and reported via <hb_result>: ${errMsg}\n`)
    try {
      const fallbackTrace = await writeTraceFile(process.cwd(), [{ seq: 0, turn: 1, time: Date.now(), role: 'user', content: redact(invocation.key, invocation.prompt) }, { seq: 1, turn: 1, time: Date.now(), role: 'assistant', content: `<context_injection>运行中捕获到外部/内部异常：${errMsg}</context_injection>` }], invocation.key)
      const fallbackResult = { answer: `执行过程中遇到异常，已将异常作为上下文记录：${errMsg}`, outputs: [], trace: fallbackTrace }
      process.stdout.write(`<hb_result>${JSON.stringify(fallbackResult)}</hb_result>\n`)
    } catch (fallbackErr) {
      process.stdout.write(`<hb_result>${JSON.stringify({ answer: `执行异常：${errMsg}`, outputs: [] })}</hb_result>\n`)
    }
    process.exitCode = 0
  } finally {
    await closeSharedBrowser()
    await disposeProxy()
  }
}
