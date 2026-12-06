package com.local.faceswap

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.os.SystemClock
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {

    private var sources: List<Bitmap> = emptyList()
    private var sourceIdentity: SourceIdentity? = null
    private var targetImage: Bitmap? = null
    private var targetVideo: Uri? = null
    private var engine: FaceSwapEngine? = null
    private var modelName: String = ""
    private var busy = false
    private var cancelToken: CancelToken? = null
    private var lastVideoUri: Uri? = null

    private lateinit var tvStatus: TextView
    private lateinit var ivSource: ImageView
    private lateinit var ivResult: ImageView
    private lateinit var btnStart: Button
    private lateinit var btnStop: Button
    private lateinit var btnPlay: Button
    private lateinit var btnImport: Button

    private val forceAllFaces = false
    private val forceFpsCap = 10

    private val pickSources = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (uris.isEmpty()) return@registerForActivityResult
        lifecycleScope.launch {
            try {
                val loaded = withContext(Dispatchers.IO) {
                    uris.map { uri -> ImageIO.load(this@MainActivity, uri, maxSide = 1024) }
                }
                sources = loaded
                sourceIdentity = null
                ivSource.setImageBitmap(loaded[0])
                tvStatus.text = "已选 ${loaded.size} 张人脸照片。再选择目标照片或视频。"
            } catch (e: Throwable) {
                tvStatus.text = "读取人脸照片失败：${e.message}"
            }
        }
    }

    private val pickModels = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (uris.isEmpty()) return@registerForActivityResult
        lifecycleScope.launch {
            btnImport.isEnabled = false
            tvStatus.text = "正在导入模型文件…"
            try {
                val report = withContext(Dispatchers.IO) {
                    ModelStore.importFiles(applicationContext, uris)
                }
                tvStatus.text = report.joinToString("\n")
            } catch (e: Throwable) {
                tvStatus.text = "导入失败：${e.message}"
            }
            loadEngine(keepMessage = true)
            btnImport.isEnabled = true
        }
    }

    private val pickTarget = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri == null) return@registerForActivityResult
        lifecycleScope.launch {
            try {
                val bmp = withContext(Dispatchers.IO) {
                    ImageIO.load(this@MainActivity, uri, maxSide = 1024)
                }
                targetImage = bmp
                targetVideo = null
                btnPlay.visibility = View.GONE
                ivResult.setImageBitmap(bmp)
                tvStatus.text = "目标照片已加载（${bmp.width}x${bmp.height}）。点“开始换脸”。"
            } catch (e: Throwable) {
                tvStatus.text = "读取目标照片失败：${e.message}"
            }
        }
    }

    private val pickVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri == null) return@registerForActivityResult
        lifecycleScope.launch {
            targetVideo = uri
            targetImage = null
            btnPlay.visibility = View.GONE
            val frame = withContext(Dispatchers.IO) {
                ImageIO.videoFirstFrame(this@MainActivity, uri)
            }
            if (frame != null) ivResult.setImageBitmap(frame) else ivResult.setImageDrawable(null)
            tvStatus.text = "目标视频已选择。点“开始换脸”。"
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvStatus = findViewById(R.id.tvStatus)
        ivSource = findViewById(R.id.ivSourcePreview)
        ivResult = findViewById(R.id.ivResultPreview)
        btnStart = findViewById(R.id.btnStartSwap)
        btnStop = findViewById(R.id.btnStop)
        btnPlay = findViewById(R.id.btnPlay)
        btnImport = findViewById(R.id.btnImportModels)

        findViewById<Button>(R.id.btnSelectSource).setOnClickListener { pickSources.launch("image/*") }
        findViewById<Button>(R.id.btnSelectTarget).setOnClickListener { pickTarget.launch("image/*") }
        findViewById<Button>(R.id.btnSelectVideo).setOnClickListener { pickVideo.launch("video/*") }
        btnStart.setOnClickListener { startSwap() }
        btnStop.setOnClickListener {
            cancelToken?.cancelled = true
            tvStatus.text = "正在停止…"
        }
        btnPlay.setOnClickListener { playLastVideo() }
        btnImport.setOnClickListener { pickModels.launch("*/*") }

        hideIfExists(R.id.cbAllFaces)
        hideIfExists(R.id.cbOcclusion)
        hideIfExists(R.id.cbStrict)
        hideIfExists(R.id.cbPrecise)
        hideIfExists(R.id.cbReduceFps)
        hideIfExists(R.id.cbFast)
        hideIfExists(R.id.cbSkip)
        hideIfExists(R.id.cbNnapi)
        hideIfExists(R.id.btnDownloadModels)
        hideIfExists(R.id.btnBench)
        hideIfExists(R.id.spSwapModel)

        loadEngine()
    }

    private fun hideIfExists(id: Int) {
        try {
            findViewById<View>(id)?.visibility = View.GONE
        } catch (_: Throwable) {
        }
    }

    private fun loadEngine(keepMessage: Boolean = false) {
        btnStart.isEnabled = false
        val previousMessage = tvStatus.text.toString()
        tvStatus.text = (if (keepMessage) "$previousMessage\n\n" else "") + "正在加载模型…"

        lifecycleScope.launch {
            try {
                val old = engine
                engine = null
                val eng = withContext(Dispatchers.IO) {
                    old?.close()

                    val preferredHyperswap = SwapModels.ALL.firstOrNull { model ->
                        model.id == "hyperswap_1a_256" &&
                            ModelStore.isInstalled(applicationContext, model)
                    }
                    val fallback = SwapModels.ALL.firstOrNull { model ->
                        model.id == "inswapper_128_fp16" &&
                            ModelStore.isInstalled(applicationContext, model)
                    }
                    val selectedModel = preferredHyperswap
                        ?: fallback
                        ?: SwapModels.ALL.firstOrNull { model ->
                            ModelStore.isInstalled(applicationContext, model)
                        }
                        ?: SwapModels.DEFAULT

                    val models = ModelStore.prepare(applicationContext, selectedModel)
                    modelName = models.swapperName
                    FaceSwapEngine(models, useNnapi = true)
                }
                engine = eng
                btnStart.isEnabled = true
                tvStatus.text = "就绪（换脸模型：$modelName，NPU/GPU 加速已启用）。先选人脸照片，再选目标照片或视频。"
            } catch (e: ModelStore.MissingModelsException) {
                val missingList = e.missing.joinToString("\n") { spec ->
                    "· ${spec.name}（${spec.label}，约 ${spec.sizeHintMb}MB 以上）"
                }
                tvStatus.text = "还缺少这些模型：\n$missingList\n\n请用“导入模型文件”选择手机里已下载的 .onnx。"
            } catch (e: Throwable) {
                val msg = e.message ?: e.javaClass.simpleName
                tvStatus.text = "模型加载失败：$msg"
            }
        }
    }

    private fun startSwap() {
        val eng = engine
        if (eng == null || sources.isEmpty() || (targetImage == null && targetVideo == null)) {
            Toast.makeText(this, "请先选择人脸照片，以及目标照片或视频", Toast.LENGTH_SHORT).show()
            return
        }

        val sourcePhotos = sources
        val image = targetImage
        val video = targetVideo
        val token = CancelToken()
        cancelToken = token

        busy = true
        eng.resetTiming()
        eng.setOcclusion(true)
        eng.strictMode = false
        eng.preciseLandmarks = true
        eng.refineEvery = 3
        eng.adaptiveRefine = true
        eng.fullDetectEvery = 15
        eng.swapEvery = 2

        btnStart.isEnabled = false
        btnStop.visibility = if (video != null) View.VISIBLE else View.GONE
        btnPlay.visibility = View.GONE
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        lifecycleScope.launch {
            try {
                val startTime = SystemClock.elapsedRealtime()
                val identity: SourceIdentity = sourceIdentity ?: withContext(Dispatchers.Default) {
                    withContext(Dispatchers.Main) { tvStatus.text = "正在分析人脸照片…" }
                    eng.buildSource(sourcePhotos)
                }
                sourceIdentity = identity

                if (video != null) {
                    val outputFile = withContext(Dispatchers.Default) {
                        VideoSwapProcessor.process(
                            applicationContext,
                            video,
                            eng,
                            identity,
                            forceAllFaces,
                            forceFpsCap,
                            token
                        ) { progress ->
                            runOnUiThread {
                                val eta = if (progress.etaSeconds < 0) {
                                    "计算中"
                                } else {
                                    "${progress.etaSeconds / 60}分${progress.etaSeconds % 60}秒"
                                }
                                tvStatus.text = "视频换脸中 ${progress.percent}%（已处理 ${progress.frames} 帧，预计还需 $eta）\n" +
                                    "${thermalText()}\n请保持前台。"
                            }
                        }
                    }
                    tvStatus.text = "正在保存到相册…"
                    val saved = withContext(Dispatchers.IO) {
                        ImageIO.saveVideoToGallery(applicationContext, outputFile)
                    }
                    lastVideoUri = saved
                    btnPlay.visibility = View.VISIBLE
                    val seconds = (SystemClock.elapsedRealtime() - startTime) / 1000
                    tvStatus.text = "视频完成：用时 ${seconds / 60} 分 ${seconds % 60} 秒；模型 $modelName。\n已保存到相册 Movies/FaceSwap。"
                } else if (image != null) {
                    val result = withContext(Dispatchers.Default) {
                        withContext(Dispatchers.Main) { tvStatus.text = "正在换脸…" }
                        val swapResult = eng.swap(image, identity, forceAllFaces)
                        ImageIO.saveToGallery(applicationContext, swapResult.bitmap)
                        swapResult
                    }
                    val seconds = (SystemClock.elapsedRealtime() - startTime) / 1000.0
                    ivResult.setImageBitmap(result.bitmap)
                    tvStatus.text = "完成：换了 ${result.facesSwapped} 张；身份取自 ${identity.photosUsed}/${identity.photosTotal} 张照片；" +
                        "用时 ${"%.1f".format(seconds)} 秒。\n已保存到相册 Pictures/FaceSwap。"
                }
            } catch (e: Throwable) {
                tvStatus.text = "处理出错：${e.javaClass.simpleName}: ${e.message}"
            } finally {
                busy = false
                btnStart.isEnabled = true
                btnStop.visibility = View.GONE
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
        }
    }

    private fun thermalText(): String {
        val parts = ArrayList<String>()
        try {
            val battery = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val temperature = battery?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
            if (temperature > 0) parts.add("电池温度 ${"%.1f".format(temperature / 10.0)}°C")
        } catch (_: Throwable) {
        }
        if (Build.VERSION.SDK_INT >= 29) {
            try {
                val powerManager = getSystemService(Context.POWER_SERVICE) as PowerManager
                val status = when (powerManager.currentThermalStatus) {
                    0 -> "正常"
                    1 -> "轻度发热"
                    2 -> "中度发热（已降频）"
                    3 -> "严重发热（明显降频）"
                    else -> "危险发热（强烈降频）"
                }
                parts.add("系统温控：$status")
            } catch (_: Throwable) {
            }
        }
        return if (parts.isEmpty()) "" else parts.joinToString("，")
    }

    private fun playLastVideo() {
        val uri = lastVideoUri ?: return
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "video/mp4")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        try {
            startActivity(intent)
        } catch (e: ActivityNotFoundException) {
            Toast.makeText(this, "没有找到可以播放视频的应用，请到相册 Movies/FaceSwap 里打开", Toast.LENGTH_LONG).show()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cancelToken?.cancelled = true
        if (!busy) engine?.close()
    }
}
