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
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.Spinner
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
    private var currentSpec: SwapModelSpec = SwapModels.DEFAULT
    private var busy = false
    private var cancelToken: CancelToken? = null
    private var lastVideoUri: Uri? = null
    private var preparedVideoSource: VideoSourceFile? = null

    private lateinit var tvStatus: TextView
    private lateinit var ivSource: ImageView
    private lateinit var ivResult: ImageView
    private lateinit var btnStart: Button
    private lateinit var btnStop: Button
    private lateinit var btnPlay: Button
    private lateinit var btnImport: Button
    private lateinit var btnBench: Button

    private val forceAllFaces = false
    private val forceFpsCap = 30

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
                val report = withContext(Dispatchers.IO) { ModelStore.importFiles(applicationContext, uris) }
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
                val bmp = withContext(Dispatchers.IO) { ImageIO.load(this@MainActivity, uri, maxSide = 1024) }
                targetImage = bmp
                targetVideo = null
                preparedVideoSource = null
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
            preparedVideoSource = null
            btnPlay.visibility = View.GONE
            try {
                tvStatus.text = "正在准备视频文件（首次复制，之后可复用分析缓存）…"
                val prepared = withContext(Dispatchers.IO) {
                    VideoSwapCacheStore.prepareSource(applicationContext, uri)
                }
                preparedVideoSource = prepared
                val frame = withContext(Dispatchers.IO) { ImageIO.videoFirstFrame(this@MainActivity, uri) }
                if (frame != null) ivResult.setImageBitmap(frame) else ivResult.setImageDrawable(null)
                val hasCache = java.io.File(prepared.cacheDirectory, "analysis_v1.bin").isFile
                tvStatus.text = if (hasCache) "目标视频已选择，发现历史分析缓存；开始时会校验视频、模型与参数，匹配后走极速二次换脸。" else
                    "目标视频已选择。首次换脸会建立分析缓存，之后更换人物可复用。"
            } catch (e: Throwable) {
                tvStatus.text = "准备视频文件失败：${e.message}"
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        // 高通 NPU 需要：驱动库目录、编译缓存目录（必须在任何模型加载之前设置）
        try {
            android.system.Os.setenv("ADSP_LIBRARY_PATH", applicationInfo.nativeLibraryDir, true)
        } catch (_: Throwable) {
        }
        Ort.cacheDir = java.io.File(filesDir, "qnn_cache").apply { mkdirs() }
        Ort.recoverFromCrash()
        // 上次加载模型时闪退了？连续两次闪退就进安全模式（全部用 CPU）
        var crashNote: String? = null
        if (Ort.previousRunCrashed()) {
            val prefs = getSharedPreferences("faceswap", Context.MODE_PRIVATE)
            val n = prefs.getInt("crash_count", 0) + 1
            prefs.edit().putInt("crash_count", n).apply()
            if (n >= 2) Ort.npuEnabled = false
            crashNote = "上次加载模型时闪退了（连续第 $n 次）。\n" +
                (if (n >= 2) "本次已进入安全模式：全部模型用 CPU。\n" else "") +
                "\n最后的记录：\n" + Ort.tailLog(12) + "\n\n请把这个画面截图发给我。"
        }
        Ort.resetLog()

        tvStatus = findViewById(R.id.tvStatus)
        ivSource = findViewById(R.id.ivSourcePreview)
        ivResult = findViewById(R.id.ivResultPreview)
        btnStart = findViewById(R.id.btnStartSwap)
        btnStop = findViewById(R.id.btnStop)
        btnPlay = findViewById(R.id.btnPlay)
        btnImport = findViewById(R.id.btnImportModels)
        btnBench = findViewById(R.id.btnBench)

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
        findViewById<Button>(R.id.btnBench).setOnClickListener { runBenchmark() }
        if (crashNote != null) {
            androidx.appcompat.app.AlertDialog.Builder(this)
                .setTitle("上次闪退了")
                .setMessage(crashNote)
                .setCancelable(false)
                .setPositiveButton("继续加载") { _, _ -> loadEngine() }
                .show()
        } else {
            loadEngine()
        }
    }

    /** 换脸模型下拉框：列出已导入的换脸模型，选了就保存并重新加载。 */
    private fun refreshModelSpinner() {
        val sp = findViewById<Spinner>(R.id.spSwapModel) ?: return
        val installed = SwapModels.ALL.filter { ModelStore.isInstalled(applicationContext, it) }
        sp.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, installed.map { it.label })
        val idx = installed.indexOfFirst { it.id == currentSpec.id }
        if (idx >= 0) sp.setSelection(idx, false)
        sp.visibility = if (installed.size > 1) View.VISIBLE else View.GONE
        sp.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val spec = installed.getOrNull(position) ?: return
                if (spec.id == currentSpec.id || busy) return
                getSharedPreferences("faceswap", Context.MODE_PRIVATE).edit().putString("swap_model", spec.id).apply()
                // 换脸模型不同，身份向量归一化/转换方式可能不同，必须用当前模型重新提取。
                sourceIdentity = null
                loadEngine()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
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
                    val saved = getSharedPreferences("faceswap", Context.MODE_PRIVATE).getString("swap_model", null)
                    val preferred = SwapModels.ALL.firstOrNull { it.id == saved && ModelStore.isInstalled(applicationContext, it) }
                        ?: SwapModels.ALL.firstOrNull { ModelStore.isInstalled(applicationContext, it) }
                        ?: SwapModels.DEFAULT
                    currentSpec = preferred
                    val models = ModelStore.prepare(applicationContext, preferred)
                    modelName = models.swapperName
                    // NNAPI 已弃用（实测比 CPU 还慢）；改由 Ort.session 优先走高通 NPU，失败退回 CPU
                    Ort.report.clear()
                    Ort.startLoading()
                    FaceSwapEngine(models, useNnapi = false)
                }
                Ort.finishLoading()
                getSharedPreferences("faceswap", Context.MODE_PRIVATE).edit().putInt("crash_count", 0).apply()
                engine = eng
                refreshModelSpinner()
                btnStart.isEnabled = true
                val parserText = if (eng.hasParser) "嘴内保留：已启用" else "嘴内保留：未启用（没导入 bisenet 模型）"
                tvStatus.text = "就绪（换脸模型：$modelName，$parserText）。先选人脸照片，再选目标照片或视频。\n模型运行位置：\n${Ort.report.joinToString("\n")}"
            } catch (e: ModelStore.MissingModelsException) {
                Ort.finishLoading()
                val missingList = e.missing.joinToString("\n") { spec ->
                    "· ${spec.name}（${spec.label}，约 ${spec.sizeHintMb}MB 以上）"
                }
                tvStatus.text = "还缺少这些模型：\n$missingList\n\n请用“导入模型文件”选择手机里已下载的 .onnx。"
            } catch (e: Throwable) {
                Ort.finishLoading()
                val msg = e.message ?: e.javaClass.simpleName
                tvStatus.text = "模型加载失败：$msg"
            }
        }
    }

    /** 测速：用随机数据，分别测 CPU 6线程、CPU 4线程、NNAPI、NNAPI（禁用自带CPU）下换脸模型单次推理要多久。 */
    private fun runBenchmark() {
        if (busy) return
        val spec = currentSpec
        if (!ModelStore.isInstalled(applicationContext, spec)) {
            Toast.makeText(this, "还没导入换脸模型 ${spec.file}", Toast.LENGTH_SHORT).show()
            return
        }
        busy = true
        btnStart.isEnabled = false
        btnBench.isEnabled = false
        val path = java.io.File(ModelStore.dir(applicationContext), spec.file).absolutePath

        class Case(val label: String, val nnapi: Boolean, val threads: Int, val cpuDisabled: Boolean, val qnn: Boolean = false)
        val cases = listOf(
            Case("CPU 6线程（现在用的线程数）", false, 6, false),
            // NNAPI 实测比 CPU 慢很多倍，不再测；改测高通 NPU（QNN）
            Case("高通 NPU 第一次（要编译并存缓存）", false, 6, false, true),
            Case("高通 NPU 第二次（读缓存，应该快很多）", false, 6, false, true)
        )
        try {
            // NPU 的 DSP 端驱动要去这个目录找
            android.system.Os.setenv("ADSP_LIBRARY_PATH", applicationInfo.nativeLibraryDir, true)
        } catch (_: Throwable) {
        }

        lifecycleScope.launch {
            val report = StringBuilder("换脸模型 ${spec.id} 单次推理测速：\n")
            val env = ai.onnxruntime.OrtEnvironment.getEnvironment()
            try {
                for (c in cases) {
                    tvStatus.text = "$report\n正在测：${c.label}…（加载模型可能要几十秒，请别退出）"
                    val line = withContext(Dispatchers.Default) {
                        try {
                            val r = SwapBenchmark.run(env, path, spec, c.nnapi, 4, c.threads, c.cpuDisabled, c.qnn)
                            "${c.label}：加载 ${"%.1f".format(r.loadSeconds)} 秒，首次 ${r.firstMs.toInt()}ms，之后平均 ${r.avgMs.toInt()}ms"
                        } catch (e: Throwable) {
                            "${c.label}：失败（${e.javaClass.simpleName}: ${e.message}）"
                        }
                    }
                    report.append(line).append('\n')
                    tvStatus.text = report.toString()
                }
                tvStatus.text = report.toString() + "\n测完了，把这几行截图发给我。"
            } finally {
                busy = false
                btnStart.isEnabled = true
                btnBench.isEnabled = true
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
        val localVideo = preparedVideoSource
        if (video != null && (localVideo == null || !localVideo.file.isFile)) {
            Toast.makeText(this, "视频本地副本尚未准备好，请重新选择视频", Toast.LENGTH_LONG).show()
            return
        }
        val token = CancelToken()
        cancelToken = token

        busy = true
        eng.resetTiming()
        eng.setOcclusion(true)
        eng.strictMode = false
        eng.preciseLandmarks = true
        // 正脸稳定时适度复用；侧脸、低头、快速转头由引擎自动改为逐帧精修和推理。
        eng.refineEvery = 8
        eng.adaptiveRefine = true
        eng.fullDetectEvery = 10
        eng.temporalSmooth = true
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
                    var reusedAnalysisCache = false
                    val outputFile = withContext(Dispatchers.Default) {
                        VideoSwapProcessor.process(
                            applicationContext, localVideo!!.file, localVideo.sha256, localVideo.cacheDirectory,
                            eng, identity, forceAllFaces, forceFpsCap, token
                        ) { progress ->
                            reusedAnalysisCache = progress.cacheReused
                            runOnUiThread {
                                val timing = eng.timingSummary()
                                val eta = if (progress.etaSeconds < 0) "计算中" else {
                                    "${progress.etaSeconds / 60}分${progress.etaSeconds % 60}秒"
                                }
                                val cacheLabel = if (progress.cacheReused) "二次换脸：正在复用视频分析缓存" else "首次分析：正在建立视频缓存"
                                tvStatus.text = "$cacheLabel\n视频换脸中 ${progress.percent}%（已处理 ${progress.frames} 帧，预计还需 $eta）\n" +
                                    "${thermalText()}\n$timing\n请保持前台。"
                            }
                        }
                    }
                    tvStatus.text = "正在保存到相册…"
                    val saved = withContext(Dispatchers.IO) { ImageIO.saveVideoToGallery(applicationContext, outputFile) }
                    lastVideoUri = saved
                    btnPlay.visibility = View.VISIBLE
                    val seconds = (SystemClock.elapsedRealtime() - startTime) / 1000
                    tvStatus.text = "视频完成：用时 ${seconds / 60} 分 ${seconds % 60} 秒；模型 $modelName。\n" +
                        (if (reusedAnalysisCache) "本次已复用逐帧分析缓存。\n" else "本次已建立逐帧分析缓存，下次换人可复用。\n") +
                        "已保存到相册 Movies/FaceSwap。\n${eng.timingSummary()}"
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
                        "用时 ${"%.1f".format(seconds)} 秒。\n已保存到相册 Pictures/FaceSwap。\n${eng.timingSummary()}"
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
        } catch (_: ActivityNotFoundException) {
            Toast.makeText(this, "没有找到可以播放视频的应用，请到相册 Movies/FaceSwap 里打开", Toast.LENGTH_LONG).show()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cancelToken?.cancelled = true
        if (!busy) engine?.close()
    }
}
