import { useEffect, useMemo, useRef, useState, type SyntheticEvent } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import Button from '@/components/ui/Button'
import FormField from '@/components/ui/FormField'
import { FORM_INPUT_CLASS } from '@/components/ui/formStyles'
import { api } from '@/api/client'

interface Props {
  onSubmit: (config: Record<string, unknown>) => void
  disabled?: boolean
}

type AIGCTool = 'txt2img' | 'txt2video' | 'img2img'

const TEXT_TO_IMAGE_DATASETS = [
  { value: 'drawbench', label: 'evalAigcExtra.drawbench' },
  { value: 'parti', label: 'evalAigcExtra.parti' },
]

const IMAGE_DATASETS = [
  ...TEXT_TO_IMAGE_DATASETS,
]

const VIDEO_DATASETS = [
  // 安全版为默认：同条数/同类别，仅把版权·危险·未成年语义换成同类中性场景，并前置零风险场景
  { value: 'msr_vtt_safe', label: 'evalAigcExtra.videoSafe' },
  // 视频不再暴露「自定义数据集 / 不使用」：单条提示词走上方的「自定义提示词」，
  // 后端仍兼容 custom / 空值（历史任务配置与 API 直连可复现）
]

const TEXT_TO_IMAGE_METRICS = [
  { value: 'clip_score', label: 'evalAigcExtra.clipScore' },
]

const IMAGE_TO_IMAGE_METRICS = [
  { value: 'clip_score', label: 'evalAigcExtra.clipTextOnly' },
]

const VIDEO_METRICS = [
  { value: 'clip_score', label: 'evalAigcExtra.clipScore' },
]

// ── 视频生成能力表 ────────────────────────────────────────────────────
// provider + 模型前缀决定：可选分辨率档位、每档可用画幅比、可选参数、时长提示。
// 与后端 evalscope/backend/aigc_eval/models/adapters.py 的 _DASHSCOPE_VIDEO_FAMILIES 一一对应，
// 依据百炼三套官方协议整理（wan2.7 用 resolution / wan2.1~2.6 用 size / kling 用 mode）。
// 前端只负责「只展示可达选项 + 给提示」，值域校验由后端负责（非法值写进任务日志）。
interface VideoTier {
  value: string
  label: string
  ratios: string[]
}

interface VideoCapability {
  tiers: VideoTier[]
  defaultTier: string
  defaultRatio: string
  seed: boolean
  durationHint: string
  /** 该模型可选的时长（秒，字符串）。空数组 = 无法枚举（如 OpenAI 兼容透传），回退自由输入 */
  durations: string[]
  /** 自由输入时长的合法区间（秒）：仅 OpenAI 兼容来源需要（其余来源时长均为枚举下拉） */
  durationRange?: [number, number]
  /** 模型 id 是否可被识别（false 时后端必报错，前端直接拦住） */
  known: boolean
}

/** 生成 low~high 的整秒选项，供时长下拉使用（与后端 range 语义一致） */
const intRange = (low: number, high: number) => Array.from({ length: high - low + 1 }, (_, i) => String(low + i))

const RATIO_LABELS: Record<string, string> = {
  '16:9': 'evalAigcExtra.ratioLandscape',
  '9:16': 'evalAigcExtra.ratioPortrait',
  '1:1': 'evalAigcExtra.ratioSquare',
  '4:3': 'evalAigcExtra.ratioClassic',
  '3:4': 'evalAigcExtra.ratioVertical',
  '21:9': 'evalAigcExtra.ratioUltrawide',
}

const TIER_LABELS: Record<string, string> = {
  '480p': 'evalAigcExtra.tier480',
  '720p': 'evalAigcExtra.tier720',
  '1080p': 'evalAigcExtra.tier1080',
}

const KLING_TIER_LABELS: Record<string, string> = {
  '720p': 'evalAigcExtra.kling720',
  '1080p': 'evalAigcExtra.kling1080',
}

/** 火山方舟文生视频画幅比（官方可选值；adaptive 不暴露给用户，仅后端放行） */
const VOLC_RATIOS = ['16:9', '4:3', '1:1', '3:4', '9:16', '21:9']

const WAN_RATIOS: Record<string, string[]> = {
  '480p': ['16:9', '9:16', '1:1'],
  '720p': ['16:9', '9:16', '1:1', '4:3', '3:4'],
  '1080p': ['16:9', '9:16', '1:1', '4:3', '3:4'],
}

function wanCapability(
  tiers: string[], durationHint: string, defaultTier: string, durations: string[],
): VideoCapability {
  return {
    tiers: tiers.map(value => ({ value, label: TIER_LABELS[value] ?? value, ratios: WAN_RATIOS[value] ?? [] })),
    defaultTier,
    defaultRatio: '16:9',
    seed: true,
    durationHint,
    durations,
    known: true,
  }
}

/** 火山方舟 Seedance 能力：分辨率与时长都按模型分档（严格照官方模型列表）。
 *  更具体的前缀必须先判：2-0-fast / 2-0-mini 只到 720P。4k 官方仅 2-0 支持，
 *  但并发仅 1，暂不放入下拉（需要时可加）。 */
function volcengineCapability(model: string): VideoCapability {
  const name = model.trim().toLowerCase()
  const build = (tiers: string[], durationHint: string, durations: string[]): VideoCapability => ({
    tiers: tiers.map(value => ({ value, label: TIER_LABELS[value] ?? value, ratios: VOLC_RATIOS })),
    defaultTier: '720p',
    defaultRatio: '16:9',
    seed: true,
    durationHint,
    durations,
    known: true,
  })
  if (name.startsWith('doubao-seedance-2-5')) {
    return build(['480p', '720p', '1080p'], 'evalAigcExtra.duration4To30', intRange(4, 30))
  }
  if (name.startsWith('doubao-seedance-2-0-fast') || name.startsWith('doubao-seedance-2-0-mini')) {
    return build(['480p', '720p'], 'evalAigcExtra.duration4To15Limited', intRange(4, 15))
  }
  if (name.startsWith('doubao-seedance-2-0')) {
    return build(['480p', '720p', '1080p'], 'evalAigcExtra.duration4To15', intRange(4, 15))
  }
  if (name.startsWith('doubao-seedance-1-0')) {
    return build(['480p', '720p', '1080p'], 'evalAigcExtra.duration2To12', intRange(2, 12))
  }
  // 未识别的火山模型：不猜参数形态（后端同样报错）
  return { ...build(['480p', '720p'], 'evalAigcExtra.unknownVolcHint', ['5']), known: false }
}

function videoCapability(provider: string, model: string): VideoCapability {
  const name = model.trim().toLowerCase()
  if (provider === 'dashscope') {
    if (name.startsWith('kling')) {
      return {
        tiers: ['720p', '1080p'].map(value => ({
          value, label: KLING_TIER_LABELS[value], ratios: ['16:9', '9:16', '1:1'],
        })),
        defaultTier: '1080p',
        defaultRatio: '16:9',
        seed: false, // kling 不支持 seed
        durationHint: 'evalAigcExtra.duration3To15',
        durations: intRange(3, 15),
        known: true,
      }
    }
    if (name.startsWith('wan2.7')) return wanCapability(['720p', '1080p'], 'evalAigcExtra.duration2To15', '1080p', intRange(2, 15))
    if (name.startsWith('wan2.6')) return wanCapability(['720p', '1080p'], 'evalAigcExtra.duration2To15', '1080p', intRange(2, 15))
    if (name.startsWith('wan2.5')) return wanCapability(['480p', '720p', '1080p'], 'evalAigcExtra.duration5Or10', '1080p', ['5', '10'])
    if (name.startsWith('wan2.2')) return wanCapability(['480p', '1080p'], 'evalAigcExtra.duration5', '1080p', ['5'])
    if (name.includes('t2v-turbo')) return wanCapability(['480p', '720p'], 'evalAigcExtra.duration5', '720p', ['5'])
    if (name.includes('t2v-plus')) return wanCapability(['720p'], 'evalAigcExtra.duration5', '720p', ['5'])
    // 未识别的百炼视频模型：不猜参数形态（后端会明确报错）
    return { ...wanCapability(['720p', '1080p'], 'evalAigcExtra.duration2To15', '1080p', intRange(2, 15)), known: false }
  }
  if (provider === 'volcengine') return volcengineCapability(model)
  // OpenAI 兼容：分辨率/画幅比原样透传（时长无法枚举，保留自由输入）
  return {
    tiers: ['480p', '720p', '1080p'].map(value => ({
      value, label: TIER_LABELS[value], ratios: ['16:9', '9:16', '4:3', '1:1'],
    })),
    defaultTier: '720p',
    defaultRatio: '16:9',
    seed: true,
    durationHint: 'evalAigcExtra.duration5To15',
    durations: [],
    durationRange: [5, 15],
    known: true,
  }
}

/** 百炼（DashScope）地址必须配 DashScope 提供商：否则 OpenAI 兼容协议会请求
 *  {api_base}/video/generations —— 百炼无此端点（实测 404），body 形态也不同。 */
const needsDashscopeProvider = (provider: string, base: string) =>
  provider === 'dashscope' ? false : /aliyuncs\.com/i.test(base.trim())

/** 百炼 compatible-mode 是 OpenAI 兼容入口，没有视频合成端点（实测 404）；
 *  文生视频必须用 {host}/api/v1。 */
const compatibleModeVideoBase = (base: string) =>
  /aliyuncs\.com/i.test(base.trim()) && /compatible-mode/i.test(base)

const PROVIDER_OPTIONS: { value: 'openai' | 'dashscope' | 'volcengine'; label: string; apiPlaceholder: string; modelPlaceholder: string }[] = [
  {
    value: 'openai', label: 'evalAigcExtra.openai',
    apiPlaceholder: 'https://api.example.com/v1', modelPlaceholder: 'stable-diffusion-v1-5',
  },
  {
    value: 'dashscope', label: 'evalAigcExtra.dashscope',
    apiPlaceholder: 'https://dashscope.aliyuncs.com/api/v1', modelPlaceholder: 'kling/kling-v3-omni-video-generation',
  },
  {
    value: 'volcengine', label: 'evalAigcExtra.volcengine',
    apiPlaceholder: 'https://ark.cn-beijing.volces.com/api/v3', modelPlaceholder: 'doubao-seedance-2-0-260128',
  },
]

function resolveVideoSize(resolution: string, ratio: string): { width: number; height: number } {
  // Standard resolution mappings
  const presets: Record<string, Record<string, [number, number]>> = {
    '480p':  { '16:9': [854, 480], '9:16': [480, 854], '4:3': [640, 480], '1:1': [480, 480] },
    '720p':  { '16:9': [1280, 720], '9:16': [720, 1280], '4:3': [960, 720], '1:1': [720, 720] },
    '1080p': { '16:9': [1920, 1080], '9:16': [1080, 1920], '4:3': [1440, 1080], '1:1': [1080, 1080] },
  }
  const [w, h] = presets[resolution]?.[ratio] || [1280, 720]
  return { width: w, height: h }
}

export default function AIGCEvalForm({ onSubmit, disabled }: Props) {
  const { t } = useLocale()

  // API provider
  const [provider, setProvider] = useState<'openai' | 'dashscope' | 'volcengine'>('openai')
  const currentProvider = PROVIDER_OPTIONS.find(p => p.value === provider) ?? PROVIDER_OPTIONS[0]

  const [tool, setTool] = useState<AIGCTool>('txt2img')

  const handleToolChange = (newTool: AIGCTool) => {
    setTool(newTool)
    setSelectedPrompt([])
    setPromptSearch('')
    setPromptPage(0)
    setCatalogError(false)
    if (newTool !== 'txt2video' && provider === 'volcengine') setProvider('openai')
    if (newTool === 'txt2video') {
      setPromptDataset('msr_vtt_safe')
      setMetrics(['clip_score'])
    } else if (newTool === 'img2img') {
      setPromptDataset('drawbench')
      setMetrics(['clip_score'])
    } else {
      setPromptDataset('drawbench')
      setMetrics(['clip_score'])
    }
  }

  // API fields
  const [model, setModel] = useState('')
  const [apiBase, setApiBase] = useState('')
  const [apiKey, setApiKey] = useState('')


  // Generation params
  const [width, setWidth] = useState('1024')
  const [height, setHeight] = useState('1024')
  const [steps] = useState('50')
  const [guidance] = useState('7.5')

  const [seed, setSeed] = useState('42')
  // 文生图可选参数独立保存，避免切换工具改变其他模式的默认值。
  const [imageSteps, setImageSteps] = useState('')
  const [imageGuidance, setImageGuidance] = useState('')
  const [imageSeed, setImageSeed] = useState('')

  // Video-specific params
  const [videoDuration, setVideoDuration] = useState('5')
  // Video resolution + aspect ratio (replaces width/height)
  const [videoResolution, setVideoResolution] = useState('720p')
  const [videoAspectRatio, setVideoAspectRatio] = useState('16:9')

  // 由 provider + 模型前缀推导的生成能力（可选档位/画幅比/时长/可选参数）
  const videoCap = useMemo(() => videoCapability(provider, model), [provider, model])

  // 时长与分辨率一样按模型给可选项；当前值在新模型下不可用时回落到 5 秒
  // （5 秒是所有受支持模型都合法的值），纯渲染期派生，无需额外 effect。
  const durationOptions = videoCap.durations
  const videoDurationValue = durationOptions.includes(videoDuration)
    ? videoDuration
    : (durationOptions.includes('5') ? '5' : durationOptions[0] ?? videoDuration)

  // 切换供应商或模型后，把已不可用的分辨率回落到该模型默认档位（用户在界面上可见）
  useEffect(() => {
    if (tool !== 'txt2video') return
    if (!videoCap.tiers.some(tier => tier.value === videoResolution)) {
      setVideoResolution(videoCap.defaultTier)
    }
  }, [tool, videoCap, videoResolution])

  // 画幅比同理：当前档位不支持时回落到默认（或该档位第一个）比例
  useEffect(() => {
    if (tool !== 'txt2video') return
    const tier = videoCap.tiers.find(item => item.value === videoResolution) ?? videoCap.tiers[0]
    if (tier && !tier.ratios.includes(videoAspectRatio)) {
      setVideoAspectRatio(tier.ratios.includes(videoCap.defaultRatio) ? videoCap.defaultRatio : tier.ratios[0])
    }
  }, [tool, videoCap, videoResolution, videoAspectRatio])

  const videoRatios = (videoCap.tiers.find(tier => tier.value === videoResolution) ?? videoCap.tiers[0])?.ratios ?? []

  const [customPrompt, setCustomPrompt] = useState('')
  const [referenceImageBase64, setReferenceImageBase64] = useState('')
  const [referenceImageName, setReferenceImageName] = useState('')
  const referenceReader = useRef<FileReader | null>(null)

  // Eval config
  const [promptDataset, setPromptDataset] = useState('drawbench')
  const [promptLimit, setPromptLimit] = useState('1')
  const [randomPrompt, setRandomPrompt] = useState(false)
  const [preview, setPreview] = useState<{ key: string; prompts: string[] } | null>(null)
  const [promptSearch, setPromptSearch] = useState('')
  const [promptPage, setPromptPage] = useState(0)
  const [promptCatalog, setPromptCatalog] = useState<{ key: string; prompts: string[] } | null>(null)
  const [catalogError, setCatalogError] = useState(false)
  const [catalogRetry, setCatalogRetry] = useState(0)
  const [selectedPrompt, setSelectedPrompt] = useState<{ key: string; index: number; text: string }[]>([])
  const catalogKey = JSON.stringify([tool, promptDataset])
  const activePrompts = selectedPrompt.filter(item => item.key === catalogKey)
  const catalog = promptCatalog?.key === catalogKey ? promptCatalog.prompts : null
  const matchingPrompts = (catalog ?? []).map((text, index) => ({ text, index }))
    .filter(({ text }) => text.toLowerCase().includes(promptSearch.trim().toLowerCase()))
  const pageCount = Math.max(1, Math.ceil(matchingPrompts.length / 20))
  const currentPage = Math.min(promptPage, pageCount - 1)
  const pagePrompts = matchingPrompts.slice(currentPage * 20, (currentPage + 1) * 20)

  useEffect(() => {
    if (tool === 'img2img') return
    let active = true
    api<{ prompts: string[] }>('/api/v1/aigc/prompts/preview', {
      tool, dataset: promptDataset, limit: 10000, random: false, seed: 42,
    }).then(result => {
      if (active) { setPromptCatalog({ key: catalogKey, prompts: result.prompts }); setCatalogError(false) }
    }).catch(() => { if (active) setCatalogError(true) })
    return () => { active = false }
  }, [tool, promptDataset, catalogKey, catalogRetry])

  const [previewLoading, setPreviewLoading] = useState(false)
  const [previewError, setPreviewError] = useState('')
  const [metrics, setMetrics] = useState<string[]>(['clip_score'])

  // Image API seed may be omitted; the backend uses 42 for prompt sampling in that case.
  const promptSeed = tool === 'txt2video'
    ? (videoCap.seed ? Number(seed) || 42 : 42)
    : (imageSeed === '' ? 42 : Number(imageSeed))
  const previewKey = JSON.stringify([tool, promptDataset, promptLimit, randomPrompt, promptSeed])
  const selectedPrompts = preview?.key === previewKey ? preview.prompts : null

  const loadPreview = async () => {
    const limit = Number(promptLimit)
    if (!Number.isInteger(limit) || limit < 1 || limit > 10000 || !Number.isSafeInteger(promptSeed)) {
      setPreviewError(t('evalAigcExtra.previewInvalid'))
      return
    }
    const key = previewKey
    setPreviewLoading(true)
    setPreviewError('')
    try {
      const result = await api<{ prompts: string[]; count: number }>('/api/v1/aigc/prompts/preview', {
        tool, dataset: promptDataset, limit, random: randomPrompt, seed: promptSeed,
      })
      setPreview({ key, prompts: result.prompts })
    } catch {
      setPreviewError(t('evalAigcExtra.previewFailed'))
    } finally {
      setPreviewLoading(false)
    }
  }

  const [errors, setErrors] = useState<Record<string, string>>({})

  const handleReferenceImageChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    referenceReader.current?.abort()
    referenceReader.current = null
    setReferenceImageBase64('')
    const file = e.target.files?.[0]
    setReferenceImageName(file?.name ?? '')
    if (!file) {
      return
    }
    if (file.size > 10 * 1024 * 1024 || !['image/png', 'image/jpeg', 'image/webp', 'image/bmp'].includes(file.type)) {
      setErrors(previous => ({ ...previous, referenceImage: t('evalAigcExtra.referenceFormatError') }))
      return
    }
    const reader = new FileReader()
    referenceReader.current = reader
    reader.onload = () => {
      if (referenceReader.current === reader && typeof reader.result === 'string') {
        setReferenceImageBase64(reader.result)
        setErrors(previous => ({ ...previous, referenceImage: '' }))
      }
    }
    reader.onerror = () => setErrors(previous => ({ ...previous, referenceImage: t('evalAigcExtra.referenceReadError') }))
    reader.readAsDataURL(file)
  }

  const handleSubmit = (e: SyntheticEvent<HTMLFormElement>) => {
    e.preventDefault()
    const newErrors: Record<string, string> = {}

    if (!model.trim()) newErrors.model = t('evalAigcExtra.required')
    if (!apiBase.trim()) newErrors.apiBase = t('evalAigcExtra.required')
    if (!apiKey.trim()) newErrors.apiKey = t('evalAigcExtra.required')

    if (Object.keys(newErrors).length > 0) { setErrors(newErrors); return }
    if (tool === 'img2img') {
      if (!referenceImageBase64) newErrors.referenceImage = errors.referenceImage || t('evalAigcExtra.referenceRequired')
      if (!customPrompt.trim()) newErrors.customPrompt = t('evalAigcExtra.editPromptRequired')
      if (provider === 'dashscope' && !/^qwen-image-2\.0(?:-pro)?(?:-\d{4}-\d{2}-\d{2})?$/.test(model.trim())) {
        newErrors.model = t('evalAigcExtra.editModelError')
      }
      if (provider === 'dashscope' && (!apiBase.trim().replace(/\/$/, '').endsWith('/api/v1') || apiBase.includes('compatible-mode'))) {
        newErrors.apiBase = t('evalAigcExtra.editBaseError')
      }
      const w = Number(width), h = Number(height)
      if (!Number.isInteger(w) || !Number.isInteger(h) || w < 256 || h < 256 || w > 2048 || h > 2048
        || (provider === 'dashscope' && (w * h < 512 * 512 || w * h > 2048 * 2048))) {
        newErrors.imageSize = provider === 'dashscope'
          ? t('evalAigcExtra.editSizeError')
          : t('evalAigcExtra.imageSizeApiError')
      }
      if (provider === 'dashscope' && imageSeed !== '' && (!Number.isSafeInteger(Number(imageSeed)) || Number(imageSeed) < 0 || Number(imageSeed) > 2147483647)) {
        newErrors.imageParams = t('evalAigcExtra.editSeedError')
      }

      if (Object.keys(newErrors).length > 0) { setErrors(newErrors); return }
    }
    setErrors({})

    const modelConfig: Record<string, unknown> = {
      model_name_or_path: model.trim(),
      model_type: tool,
      model_source: 'api',
      api_base: apiBase.trim(),
      provider,
    }
    if (provider === 'volcengine' && tool !== 'txt2video') {
      newErrors.provider = t('evalAigcExtra.volcVideoOnly')
      setErrors(newErrors)
      return
    }
    // 百炼地址必须选 DashScope 提供商，否则必 404（见 needsDashscopeProvider 注释）
    if (tool === 'txt2video' && needsDashscopeProvider(provider, apiBase)) {
      newErrors.provider = t('evalAigcExtra.dashscopeProviderError')
      setErrors(newErrors)
      return
    }
    // compatible-mode 是 OpenAI 兼容入口，没有视频合成端点（见 compatibleModeVideoBase 注释）
    if (tool === 'txt2video' && compatibleModeVideoBase(apiBase)) {
      newErrors.apiBase = t('evalAigcExtra.videoBaseError')
      setErrors(newErrors)
      return
    }
    if (apiKey.trim()) modelConfig.api_key = apiKey.trim()

    const cap = videoCapability(provider, model)
    if (tool === 'txt2video' && !cap.known) {
      newErrors.model = provider === 'dashscope'
        ? t('evalAigcExtra.unknownDashscopeModel')
        : t('evalAigcExtra.unknownVolcModel')
      setErrors(newErrors)
      return
    }
    // OpenAI 兼容来源的时长是自由输入：先按区间拦住，给出可读错误；
    // 后端同样显式报错、不静默改值（填 3 秒不会被悄悄跑成 5 秒）。
    if (tool === 'txt2video' && cap.durationRange) {
      const [low, high] = cap.durationRange
      const rawDuration = videoDurationValue === '' ? String(low) : videoDurationValue
      const parsedDuration = Number(rawDuration)
      if (!Number.isInteger(parsedDuration) || parsedDuration < low || parsedDuration > high) {
        newErrors.duration = t('evalAigcExtra.durationError', { low, high, rawDuration })
        setErrors(newErrors)
        return
      }
    }

    const generateConfig: Record<string, unknown> = {
      width: Number(width) || 512,
      height: Number(height) || 512,
      num_inference_steps: Number(steps) || 50,
      guidance_scale: Number(guidance) || 7.5,

      seed: Number(seed) || 42,
    }

    if (tool === 'txt2img' || tool === 'img2img') {
      const optional = { num_inference_steps: provider === 'dashscope' ? '' : imageSteps, guidance_scale: provider === 'dashscope' ? '' : imageGuidance, seed: imageSeed }
      for (const [name, raw] of Object.entries(optional)) {
        const value = Number(raw)
        if (raw !== '' && (!Number.isFinite(value)
          || (name !== 'guidance_scale' && !Number.isInteger(value))
          || (name === 'num_inference_steps' && (value < 1 || value > 200))
          || (name === 'guidance_scale' && (value < 1 || value > 30))
          || (name === 'seed' && !Number.isSafeInteger(value)))) {
          setErrors({ imageParams: t('evalAigcExtra.imageParamsError') })
          return
        }
        generateConfig[name] = raw === '' ? null : value
      }
    }

    if (tool === 'txt2img') {
      const w = Number(width), h = Number(height)
      if (!Number.isInteger(w) || !Number.isInteger(h) || w < 256 || h < 256 || w > 2048 || h > 2048) {
        setErrors({ imageSize: t('evalAigcExtra.imageSizeServerError') })
        return
      }
      if (provider === 'dashscope') {
        if (!/^(qwen-image-2\.0(-2026-03-03|-pro(-2026-(03-03|04-22|06-22))?)?|wan2\.(6-t2i|5-t2i-preview|2-t2i-(plus|flash))|wanx2\.(1-t2i-(plus|turbo)|0-t2i-turbo))$/.test(model.trim())) {
          setErrors({ model: t('evalAigcExtra.imageModelError') })
          return
        }
        if (!apiBase.trim().endsWith('/api/v1') || apiBase.includes('compatible-mode')) {
          setErrors({ apiBase: t('evalAigcExtra.imageBaseError') })
          return
        }
        const pixels = w * h
        const largeWan = ['wan2.6-t2i', 'wan2.5-t2i-preview'].includes(model.trim())
        const validSize = largeWan ? pixels >= 1280 * 1280 && pixels <= 1440 * 1440 && w / h >= 0.25 && w / h <= 4
          : model.startsWith('qwen-image') ? pixels >= 512 * 512 && pixels <= 2048 * 2048
          : w >= 512 && w <= 1440 && h >= 512 && h <= 1440
        if (!validSize) {
          setErrors({ imageSize: largeWan ? t('evalAigcExtra.wanSizeError') : t('evalAigcExtra.dashscopeSizeError') })
          return
        }
        if (imageSeed !== '' && (Number(imageSeed) < 0 || Number(imageSeed) > 2147483647)) {
          setErrors({ imageParams: t('evalAigcExtra.seedError') })
          return
        }
      }
      generateConfig.width = w
      generateConfig.height = h
    }

    if (tool === 'txt2video') {
      const size = resolveVideoSize(videoResolution, videoAspectRatio)
      generateConfig.width = size.width
      generateConfig.height = size.height
      generateConfig.resolution = videoResolution
      generateConfig.ratio = videoAspectRatio
      generateConfig.duration = videoDurationValue === '' ? 5 : Number(videoDurationValue)
      // 模型不支持 seed 时不发送（避免调用方以为种子生效）
      if (!cap.seed) delete generateConfig.seed
      delete generateConfig.num_inference_steps
      delete generateConfig.guidance_scale
    }
    const evalConfig: Record<string, unknown> = { metrics }
    if (tool !== 'img2img') {
      Object.assign(evalConfig, {
        // 图片工具只允许内置数据集，避免旧状态把已删除的选项提交到后端。
        prompt_dataset: tool !== 'txt2video' && promptDataset !== 'parti' ? 'drawbench' : promptDataset,
        prompt_limit: Number(promptLimit) || 1,
        random_prompt: randomPrompt,
      })
    }

    if (referenceImageBase64) {
      evalConfig.reference_image = referenceImageBase64
    }
    if (customPrompt.trim()) {
      evalConfig.custom_prompt = customPrompt.trim()
    } else if (tool !== 'img2img' && activePrompts.length) {
      evalConfig.selected_prompts = activePrompts.map(item => item.text)
      evalConfig.prompt_limit = activePrompts.length
      evalConfig.random_prompt = false
    }

    onSubmit({
      eval_backend: 'AIGCEval',
      eval_config: {
        tool,
        model: modelConfig,
        generate: generateConfig,
        eval: evalConfig,
      },
    })
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      {/* Tool Selector */}
      <div className="flex items-center gap-3 border-b border-[var(--border-md)] pb-4">
        <span className="text-sm font-medium text-[var(--text)]">{t('aigc.toolType')}</span>
        <select value={tool} onChange={e => handleToolChange(e.target.value as AIGCTool)} className={FORM_INPUT_CLASS + ' !w-auto'}>
          <option value="txt2img">{t('aigc.txt2img')}</option>
          <option value="txt2video">{t('aigc.txt2video')}</option>
          <option value="img2img">{t('aigc.img2img')}</option>
        </select>
      </div>


      {/* Model Configuration */}
      <h4 className="text-sm font-medium text-[var(--text)] border-b border-[var(--border-md)] pb-2">
        {t('aigc.modelConfig')}
      </h4>
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">

        <>
          <FormField label={t('evalAigcExtra.apiProvider')} className="md:col-span-2">
            <select value={provider} onChange={e => {
              const next = e.target.value as typeof provider
              setProvider(next)
              if (errors.provider) setErrors(p => ({ ...p, provider: '' }))
              if (next === 'volcengine' && tool !== 'txt2video') setTool('txt2video')
            }} className={FORM_INPUT_CLASS}>
              {PROVIDER_OPTIONS.filter(p => tool === 'txt2video' || p.value === 'openai' || p.value === 'dashscope').map(p => (
                <option key={p.value} value={p.value}>{t(p.label)}</option>
              ))}
            </select>
            {errors.provider && <span className="text-xs text-[var(--error)] mt-1">{errors.provider}</span>}
          </FormField>

          <FormField label={t('eval.modelName')} required error={errors.model} className="md:col-span-2">
            <input value={model}
              onChange={e => { setModel(e.target.value.trimStart()); if (errors.model) setErrors(p => ({ ...p, model: '' })) }}
              className={FORM_INPUT_CLASS} placeholder={tool === 'txt2img' && provider === 'dashscope' ? 'qwen-image-2.0-pro' : currentProvider.modelPlaceholder} />
          </FormField>

          <FormField label={t('eval.apiUrl')} required error={errors.apiBase} className="md:col-span-2">
            <input value={apiBase}
              onChange={e => {
                setApiBase(e.target.value)
                if (errors.apiBase || errors.provider) setErrors(p => ({ ...p, apiBase: '', provider: '' }))
              }}
              className={FORM_INPUT_CLASS} placeholder={currentProvider.apiPlaceholder} />
          </FormField>

          <FormField label={t('eval.apiKey')} required error={errors.apiKey} className="md:col-span-2">
            <input type="password" value={apiKey}
              onChange={e => { setApiKey(e.target.value); if (errors.apiKey) setErrors(p => ({ ...p, apiKey: '' })) }}
              className={FORM_INPUT_CLASS} placeholder="sk-..." />
          </FormField>
        </>
      </div>

      {/* Generation Parameters */}
      <h4 className="text-sm font-medium text-[var(--text)] border-b border-[var(--border-md)] pb-2 pt-4">
        {t('aigc.generateConfig')}
      </h4>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {tool === 'txt2video' ? (<>
          <FormField label={t('evalAigcExtra.resolution')}>
            <select value={videoResolution} onChange={e => setVideoResolution(e.target.value)} className={FORM_INPUT_CLASS}>
              {videoCap.tiers.map(tier => <option key={tier.value} value={tier.value}>{t(tier.label)}</option>)}
            </select>
          </FormField>
          <FormField label={t('evalAigcExtra.aspectRatio')}>
            <select value={videoAspectRatio} onChange={e => setVideoAspectRatio(e.target.value)} className={FORM_INPUT_CLASS}>
              {videoRatios.map(value => <option key={value} value={value}>{RATIO_LABELS[value] ? t(RATIO_LABELS[value]) : value}</option>)}
            </select>
          </FormField>
        </>) : (<>
          <FormField label={t('aigc.width')} hint={tool === 'txt2img' && provider === 'dashscope' ? t('evalAigcExtra.imageSizeHint') : t('aigc.sizeHint')}>
            <input type="number" value={width}
              onChange={e => setWidth(e.target.value.replace(/[^0-9]/g, ''))}
              className={FORM_INPUT_CLASS} placeholder="1024" />
          </FormField>
          <FormField label={t('aigc.height')} hint={tool === 'txt2img' && provider === 'dashscope' ? t('evalAigcExtra.imageSizeHint') : t('aigc.sizeHint')}>
            <input type="number" value={height}
              onChange={e => setHeight(e.target.value.replace(/[^0-9]/g, ''))}
              className={FORM_INPUT_CLASS} placeholder="1024" />
          </FormField>
        </>)}

        {(tool === 'img2img' || tool === 'txt2img') && provider === 'openai' && <FormField label={t('aigc.steps')} hint={t('evalAigcExtra.stepsHint')}>
          <input type="number" value={imageSteps}
            onChange={e => setImageSteps(e.target.value)}
            className={FORM_INPUT_CLASS} placeholder={t('evalAigcExtra.leaveBlank')} />
        </FormField>}

        {(tool === 'img2img' || tool === 'txt2img') && provider === 'openai' && <FormField label={t('aigc.guidance')} hint={t('evalAigcExtra.guidanceHint')}>
          <input type="number" value={imageGuidance}
            onChange={e => setImageGuidance(e.target.value)}
            className={FORM_INPUT_CLASS} placeholder={t('evalAigcExtra.leaveBlank')} step="0.1" />
        </FormField>}

        {tool === 'txt2video' && <FormField label={t('evalAigcExtra.videoDuration')} hint={t(videoCap.durationHint)} error={errors.duration}>
          {durationOptions.length > 0 ? (
            <select value={videoDurationValue} onChange={e => setVideoDuration(e.target.value)}
              className={FORM_INPUT_CLASS}>
              {durationOptions.map(value => <option key={value} value={value}>{t('evalAigcExtra.seconds', { value })}</option>)}
            </select>
          ) : (
            <input type="number" value={videoDuration}
              onChange={e => {
                setVideoDuration(e.target.value.replace(/[^0-9]/g, ''))
                if (errors.duration) setErrors(p => ({ ...p, duration: '' }))
              }}
              className={FORM_INPUT_CLASS} step="1" placeholder="5"
              min={videoCap.durationRange?.[0]} max={videoCap.durationRange?.[1]} />
          )}
        </FormField>}

        {(tool !== 'txt2video' || videoCap.seed) ? <FormField label={t('aigc.seed')} hint={tool !== 'txt2video' ? (provider === 'dashscope' ? t('evalAigcExtra.dashscopeSeedHint') : t('evalAigcExtra.openaiSeedHint')) : undefined}>
          <input type="number" value={tool !== 'txt2video' ? imageSeed : seed}
            onChange={e => tool !== 'txt2video' ? setImageSeed(e.target.value) : setSeed(e.target.value.replace(/[^0-9]/g, ''))}
            className={FORM_INPUT_CLASS} placeholder={tool !== 'txt2video' ? t('evalAigcExtra.leaveBlank') : '42'} />
        </FormField> : null}


        {tool === 'img2img' && (
          <FormField label={t('evalAigcExtra.referenceImage')} hint={t('evalAigcExtra.referenceHint')} error={errors.referenceImage}>
            <input
              type="file"
              accept="image/png,image/jpeg,image/webp,image/bmp"
              onChange={handleReferenceImageChange}
              className={FORM_INPUT_CLASS + ' file:mr-3 file:border-0 file:bg-[var(--surface)] file:text-[var(--text)] file:px-3 file:py-1 file:rounded file:cursor-pointer text-sm'}
            />
            {referenceImageName && (
              <span className="text-xs text-[var(--text-secondary)] mt-1 block">
                {t('evalAigcExtra.selected')} {referenceImageName}
              </span>
            )}
          </FormField>
        )}
      </div>
      {tool === 'txt2img' && (errors.imageSize || errors.imageParams) && (
        <p className="text-sm text-[var(--error)]">{errors.imageSize || errors.imageParams}</p>
      )}

      {tool === 'img2img' && (errors.imageSize || errors.imageParams) && (
        <p className="text-sm text-[var(--error)]">{errors.imageSize || errors.imageParams}</p>
      )}
      {tool === 'img2img' ? (
        <FormField label={t('evalAigcExtra.customPrompt')} hint={t('evalAigcExtra.editPromptHint')} error={errors.customPrompt}>
          <textarea value={customPrompt}
            onChange={e => setCustomPrompt(e.target.value)}
            className={FORM_INPUT_CLASS + ' h-20 resize-none'}
            placeholder={t('evalAigcExtra.editPromptPlaceholder')} />
        </FormField>
      ) : (
        <FormField label={t('evalAigcExtra.customPromptOptional')} hint={t('evalAigcExtra.customPromptHint')}>
          <textarea value={customPrompt}
            onChange={e => setCustomPrompt(e.target.value)}
            className={FORM_INPUT_CLASS + ' h-20 resize-none'}
            placeholder={tool === 'txt2video' ? t('evalAigcExtra.videoPromptPlaceholder') : t('evalAigcExtra.imagePromptPlaceholder')} />
        </FormField>
      )}


      {/* Evaluation Configuration */}
      <h4 className="text-sm font-medium text-[var(--text)] border-b border-[var(--border-md)] pb-2 pt-4">
        {t('aigc.evalConfig')}
      </h4>

      {tool !== 'img2img' && (<>
      {customPrompt.trim() && (
        <div className="rounded-xl border border-[var(--border-md)] bg-[var(--bg-secondary)] p-4 text-sm text-[var(--text)]">
          <p className="font-medium mb-2">{t('evalAigcExtra.customPreviewTitle')}</p>
          <p className="whitespace-pre-wrap break-words">{customPrompt.trim()}</p>
        </div>
      )}
      <FormField label={t('aigc.promptDataset')}>
        <select value={promptDataset} disabled={!!customPrompt.trim()} onChange={e => { setPromptDataset(e.target.value); setSelectedPrompt([]); setPromptSearch(''); setPromptPage(0); setCatalogError(false) }} className={FORM_INPUT_CLASS}>
          {(tool === 'txt2video' ? VIDEO_DATASETS : tool === 'txt2img' ? TEXT_TO_IMAGE_DATASETS : IMAGE_DATASETS).map(ds => (
            <option key={ds.value} value={ds.value}>{t(ds.label)}</option>
          ))}
        </select>
      </FormField>



      {!activePrompts.length && <FormField label={t('aigc.promptLimit')}>
        <div className="flex items-center gap-3">
          <input type="number" value={promptLimit} disabled={!!customPrompt.trim()}
            onChange={e => setPromptLimit(e.target.value.replace(/[^0-9]/g, ''))}
            className={FORM_INPUT_CLASS + ' flex-1'} placeholder="100" />
          <label className="flex items-center gap-1.5 text-sm text-[var(--text)] whitespace-nowrap cursor-pointer">
            <input type="checkbox" checked={randomPrompt} disabled={!!customPrompt.trim()}
              onChange={e => setRandomPrompt(e.target.checked)}
              className="accent-[var(--accent)]" />
            {t('evalAigcExtra.randomSample')}
          </label>
        </div>
      </FormField>}
      <div className="rounded-xl border border-[var(--border-md)] p-4 space-y-3">
        <p className="text-sm font-medium text-[var(--text)]">{t('evalAigcExtra.browseTitle')}</p>
        <input className={FORM_INPUT_CLASS} value={promptSearch}
          onChange={e => { setPromptSearch(e.target.value); setPromptPage(0) }}
          placeholder={t('evalAigcExtra.searchPrompts')} aria-label={t('evalAigcExtra.searchPrompts')} />
        {catalogError ? <div role="alert" className="text-sm text-[var(--danger)]">
          {t('evalAigcExtra.previewFailed')}
          <button type="button" onClick={() => { setCatalogError(false); setCatalogRetry(v => v + 1) }} className="ml-3 text-[var(--accent)]">{t('evalAigcExtra.retry')}</button>
        </div> : !catalog ? <p role="status" className="text-sm text-[var(--text-muted)]">{t('evalAigcExtra.previewLoading')}</p> : <>
          <select className={FORM_INPUT_CLASS} aria-label={t('evalAigcExtra.selectPrompt')}
            disabled={!!customPrompt.trim()} value=""
            onChange={e => {
              if (e.target.value === '') return
              const index = Number(e.target.value)
              if (!activePrompts.some(item => item.text === catalog[index])) {
                setSelectedPrompt([...activePrompts, { key: catalogKey, index, text: catalog[index] }])
              }
            }}>
            <option value="">{t('evalAigcExtra.selectPrompt')}</option>
            {pagePrompts.map(({ text, index }) => (
              <option key={index} value={index} disabled={activePrompts.some(item => item.text === text)}>{index + 1}. {text}</option>
            ))}
          </select>
          {!matchingPrompts.length && <p className="text-sm text-[var(--text-muted)]">{t('evalAigcExtra.noPrompts')}</p>}
          <div className="flex items-center gap-3 text-sm text-[var(--text-muted)]">
            <button type="button" disabled={currentPage === 0} onClick={() => setPromptPage(currentPage - 1)} className="disabled:opacity-40">{t('evalAigcExtra.previous')}</button>
            <span>{matchingPrompts.length ? `${currentPage * 20 + 1}–${Math.min((currentPage + 1) * 20, matchingPrompts.length)} / ${matchingPrompts.length}` : '0'}</span>
            <button type="button" disabled={currentPage + 1 >= pageCount} onClick={() => setPromptPage(currentPage + 1)} className="disabled:opacity-40">{t('evalAigcExtra.next')}</button>
          </div>
        </>}
        {!!activePrompts.length && <div className="rounded-lg border border-[var(--accent)] p-3 text-sm text-[var(--text)]">
          <div className="flex items-center justify-between gap-3">
            <span className="font-medium">{t('evalAigcExtra.selectedPrompt', { count: activePrompts.length })}</span>
            <button type="button" onClick={() => setSelectedPrompt([])} disabled={!!customPrompt.trim()} className="text-[var(--accent)] disabled:opacity-40">{t('evalAigcExtra.clearSelection')}</button>
          </div>
          <div className="mt-2 flex flex-wrap gap-2">
            {activePrompts.map(item => <div key={item.index} className="flex max-w-full items-start gap-2 rounded-lg border border-[var(--border-md)] bg-white p-2">
              <span className="min-w-0 whitespace-pre-wrap break-words">{item.index + 1}. {item.text}</span>
              <button type="button" disabled={!!customPrompt.trim()} aria-label={t('evalAigcExtra.removePrompt', { index: item.index + 1 })}
                onClick={() => setSelectedPrompt(activePrompts.filter(prompt => prompt.index !== item.index))}
                className="shrink-0 text-[var(--text-muted)] disabled:opacity-40">×</button>
            </div>)}
          </div>
          {!!customPrompt.trim() && <p className="mt-2 text-[var(--text-muted)]">{t('evalAigcExtra.selectionPaused')}</p>}
        </div>}
      </div>
      {!customPrompt.trim() && !activePrompts.length && <div className="rounded-xl border border-[var(--border-md)] bg-[var(--bg-secondary)] p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-sm font-medium text-[var(--text)]">{t('evalAigcExtra.previewTitle')}</p>
            <p className="text-xs text-[var(--text-muted)] mt-1">{t('evalAigcExtra.previewHint', { mode: randomPrompt ? t('evalAigcExtra.randomMode') : t('evalAigcExtra.orderedMode'), seed: promptSeed })}</p>
          </div>
          <button type="button" onClick={loadPreview} disabled={previewLoading}
            className="rounded-lg border border-[var(--border-md)] bg-white px-3 py-2 text-sm font-medium text-[var(--text)] hover:border-[var(--accent)] disabled:opacity-50">
            {previewLoading ? t('evalAigcExtra.previewLoading') : t('evalAigcExtra.previewAction')}
          </button>
        </div>
        {previewError && <p className="text-sm text-[var(--danger)] mt-3">{previewError}</p>}
        {selectedPrompts && (<>
          <p className="text-xs text-[var(--text-muted)] mt-3">{t('evalAigcExtra.previewCount', { count: selectedPrompts.length })}</p>
          <ol className="mt-2 max-h-64 overflow-y-auto divide-y divide-[var(--border-md)]">
            {selectedPrompts.map((text, index) => (
              <li key={index} className="flex gap-3 py-2 text-sm text-[var(--text)]">
                <span className="shrink-0 tabular-nums text-[var(--text-muted)]">{index + 1}.</span>
                <span className="whitespace-pre-wrap break-words min-w-0">{text}</span>
              </li>
            ))}
          </ol>
        </>)}
      </div>}
      </>)}

      <FormField label={t('aigc.metrics')}>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
          {(tool === 'txt2video'
            ? VIDEO_METRICS
            : tool === 'img2img'
              ? IMAGE_TO_IMAGE_METRICS
              : TEXT_TO_IMAGE_METRICS).map(m => {
            const selected = metrics.includes(m.value)
            return (
              <label key={m.value} className="flex items-center gap-2 text-sm text-[var(--text)] cursor-pointer">
                <input type="checkbox" checked={selected}
                  onChange={() => {
                    const next = selected ? metrics.filter(x => x !== m.value) : [...metrics, m.value]
                    setMetrics(next)
                  }}
                  className="accent-[var(--accent)]" />
                {t(m.label)}
              </label>
            )
          })}
        </div>
      </FormField>

      <Button type="submit" variant="primary" disabled={disabled} className="btn-glow !mt-6">
        {t('aigc.startEval')}
      </Button>
    </form>
  )
}
