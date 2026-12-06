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
import android.widget.CheckBox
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
    private var busy = false
    private var cancelToken: CancelToken? = null
    private var lastVideoUri: Uri? = null

    private lateinit var tvStatus: TextView
    private lateinit var ivSource: ImageView
    private lateinit var ivResult: ImageView
    private lateinit var btnStart: Button
    private lateinit var btnStop: Button
    private lateinit var btnPlay: Button
    private lateinit var cbAll: CheckBox
    private lateinit var cbReduceFps: CheckBox
    private lateinit var cbNnapi: CheckBox
    private lateinit var cbOcclusion: CheckBox
    private lateinit var cbStrict: CheckBox
    private lateinit var cbPrecise: CheckBox
    private lateinit var cbFast: CheckBox
    private lateinit var cbSkip: CheckBox
    private lateinit var btnDownload: Button
    private lateinit var btnImport: Button
    private lateinit var spSwap: Spinner
    private lateinit var btnBench: Button
    private var swapModel: SwapModelSpec = SwapModels.DEFAULT

    private val pickSources = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (uris.isEmpty()) return@registerForActivityResult
        lifecycleScope.launch {
            try {
                val loaded = withContext(Dispatchers.IO) {
                    uris.map { ImageIO.load(this@MainActivity, it, maxSide = 1024) }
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
            setModelButtons(false)
            tvStatus.text = "正在导入模型文件（几百 MB，需要一会儿）…"
            try {
                val report = withContext(Dispatchers.IO) { ModelStore.importFiles(applicationContext, uris) }
                tvStatus.text = report.joinToString("\n")
            } catch (e: Throwable) {
                tvStatus.text = "导入失败：${e.message}"
            }
            loadEngine(cbNnapi.isChecked, keepMessage = true)
            setModelButtons(true)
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
            val frame = withContext(Dispatchers.IO) { ImageIO.videoFirstFrame(this@MainActivity, uri) }
            if (frame != null) ivResult.setImageBitmap(frame) else ivResult.setImageDrawable(null)
            tvStatus.text = "目标视频已选择。点“开始换脸”（视频要处理一段时间，期间请保持应用在前台）。"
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
        cbAll = findViewById(R.id.cbAllFaces)
        cbReduceFps = findViewById(R.id.cbReduceFps)

        findViewById<Button>(R.id.btnSelectSource).setOnClickListener { pickSources.launch("image/*") }
        findViewById<Button>(R.id.btnSelectTarget).setOnClickListener { pickTarget.launch("image/*") }
        findViewById<Button>(R.id.btnSelectVideo).setOnClickListener { pickVideo.launch("video/*") }
        btnStart.setOnClickListener { startSwap() }
        btnStop.setOnClickListener {
            cancelToken?.cancelled = true
            tvStatus.text = "正在停止…"
        }
        btnPlay.setOnClickListener { playLastVideo() }

        cbOcclusion = findViewById(R.id.cbOcclusion)
        cbStrict = findViewById(R.id.cbStrict)
        cbPrecise = findViewById(R.id.cbPrecise)
        cbFast = findViewById(R.id.cbFast)
        cbSkip = findViewById(R.id.cbSkip)
        btnDownload = findViewById(R.id.btnDownloadModels)
        btnImport = findViewById(R.id.btnImportModels)
        btnDownload.setOnClickListener { downloadModels() }
        btnImport.setOnClickListener { pickModels.launch("*/*") }
        btnBench = findViewById(R.id.btnBench)
        btnBench.setOnClickListener { runBenchmark() }
        cbNnapi = findViewById(R.id.cbNnapi)
        spSwap = findViewById(R.id.spSwapModel)

        // Keep advanced controls out of the default UI; runtime defaults are fixed in startSwap().
        listOf(cbAll, cbReduceFps, cbOcclusion, cbStrict, cbPrecise, cbFast, cbSkip, cbNnapi, spSwap)
            .forEach { it.visibility = View.GONE }

        swapModel = SwapModels.byId(getSharedPreferences("faceswap", Context.MODE_PRIVATE).getString("swap_model", null))
        refreshSpinner()
        spSwap.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val picked = SwapModels.ALL[position]
                if (picked.id == swapModel.id) return
                if (busy) {
                    refreshSpinner() // 处理中不能切换，选回原来的
                    return
                }
                swapModel = picked
                getSharedPreferences("faceswap", Context.MODE_PRIVATE).edit().putString("swap_model", picked.id).apply()
                loadEngine(cbNnapi.isChecked)
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
        cbNnapi.setOnCheckedChangeListener { _, checked -> loadEngine(checked) }
        loadEngine(false)
    }

    /** 换脸模型下拉框：标出哪些已经下载。 */
    private fun refreshSpinner() {
        val labels = SwapModels.ALL.map { m ->
            (if (ModelStore.isInstalled(applicationContext, m)) "✓ " else "（未下载）") + m.label
        }
        spSwap.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, labels)
        spSwap.setSelection(SwapModels.ALL.indexOfFirst { it.id == swapModel.id }.coerceAtLeast(0), false)
    }

    /** 加载（或按 CPU / NPU 模式重新加载）模型。 */
    private fun loadEngine(nnapi: Boolean, keepMessage: Boolean = false) {
        btnStart.isEnabled = false
        cbNnapi.isEnabled = false
        spSwap.isEnabled = false
        val prevMsg = tvStatus.text.toString()
        tvStatus.text = (if (keepMessage) prevMsg + "\n\n" else "") +
            (if (nnapi) "正在加载模型（NPU/GPU 模式，首次编译可能要几十秒到几分钟）…" else "正在加载模型…")
        val sw = swapModel
        lifecycleScope.launch {
            try {
                val old = engine
                engine = null
                val eng = withContext(Dispatchers.IO) {
                    old?.close()
                    val models = ModelStore.prepare(applicationContext, sw)
                    modelName = models.swapperName
                    FaceSwapEngine(models, nnapi)
                }
                engine = eng
                btnStart.isEnabled = true
                val optMissing = ModelStore.missing(applicationContext, sw).filter { !it.required }
                val optNote = if (optMissing.isEmpty()) "" else
                    "\n（还没有：${optMissing.joinToString("、") { it.label }}，对应功能暂不可用，点“下载模型”可补全）"
                tvStatus.text = "就绪（换脸模型：$modelName，${if (nnapi) "NPU/GPU 加速" else "CPU"}）。先选人脸照片，再选目标照片或视频。$optNote"
            } catch (e: ModelStore.MissingModelsException) {
                val list = e.missing.joinToString("\n") { "· ${it.name}（${it.label}，约 ${it.sizeHintMb}MB 以上）" }
                tvStatus.text = "还缺少这些模型：\n$list\n\n点上面的“下载 / 补全模型”（自动走镜像、断点续传），" +
                    "或者用“导入模型文件”选手机里已经下好的 .onnx。"
            } catch (e: Throwable) {
                tvStatus.text = "模型加载失败：${e.javaClass.simpleName}: ${e.message}" +
                    (if (nnapi) "\n可以取消勾选 NPU/GPU 加速，改回 CPU 模式。" else "")
            } finally {
                cbNnapi.isEnabled = true
                spSwap.isEnabled = true
                refreshSpinner()
            }
        }
    }

    private fun setModelButtons(enabled: Boolean) {
        btnDownload.isEnabled = enabled
        btnImport.isEnabled = enabled
        btnBench.isEnabled = enabled
    }

    /** 测速：所选换脸模型在 CPU 和 NPU/GPU 下各跑几次，看哪个更快。 */
    private fun runBenchmark() {
        if (busy) return
        val sw = swapModel
        if (!ModelStore.isInstalled(applicationContext, sw)) {
            tvStatus.text = "先下载所选的换脸模型（${sw.id}），再测速。"
            return
        }
        busy = true
        setModelButtons(false)
        btnStart.isEnabled = false
        cbNnapi.isEnabled = false
        spSwap.isEnabled = false
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        lifecycleScope.launch {
            val file = java.io.File(ModelStore.dir(applicationContext), sw.file)
            val env = ai.onnxruntime.OrtEnvironment.getEnvironment()
            val sb = StringBuilder("测速：${sw.id}（每种模式跑 4 次，第 1 次预热不计）\n")
            try {
                for (nnapi in listOf(false, true)) {
                    val name = if (nnapi) "NPU/GPU" else "CPU"
                    tvStatus.text = sb.toString() + "正在测 $name …（NPU 首次编译可能要几十秒到几分钟）"
                    try {
                        val r = withContext(Dispatchers.IO) { SwapBenchmark.run(env, file.absolutePath, sw, nnapi) }
                        sb.append("$name：每次推理 ${r.avgMs.toInt()}ms（第 1 次 ${r.firstMs.toInt()}ms，加载 ${"%.1f".format(r.loadSeconds)} 秒）\n")
                    } catch (e: Throwable) {
                        sb.append("$name：失败 ${e.javaClass.simpleName}: ${e.message}\n")
                    }
                    tvStatus.text = sb.toString()
                }
                sb.append(thermalText())
                tvStatus.text = sb.toString() + "\n哪个数字小用哪个。把这段截图发给我。"
            } finally {
                busy = false
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                setModelButtons(true)
                btnStart.isEnabled = engine != null
                cbNnapi.isEnabled = true
                spSwap.isEnabled = true
            }
        }
    }

    private fun downloadModels() {
        if (busy) return
        busy = true
        setModelButtons(false)
        btnStart.isEnabled = false
        cbNnapi.isEnabled = false
        spSwap.isEnabled = false
        val token = CancelToken()
        cancelToken = token
        btnStop.visibility = View.VISIBLE
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        lifecycleScope.launch {
            var ok = false
            try {
                withContext(Dispatchers.IO) {
                    ModelDownloader.downloadMissing(applicationContext, swapModel, token) { msg ->
                        runOnUiThread { tvStatus.text = msg + "\n\n请保持应用在前台。随时可以点“停止”，下次会接着下。" }
                    }
                }
                ok = true
            } catch (e: Throwable) {
                tvStatus.text = e.message ?: "下载出错"
            } finally {
                busy = false
                btnStop.visibility = View.GONE
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                setModelButtons(true)
                cbNnapi.isEnabled = true
                spSwap.isEnabled = true
            }
            if (ok) loadEngine(cbNnapi.isChecked)
        }
    }

    private fun startSwap() {
        val eng = engine
        if (eng == null || sources.isEmpty() || (targetImage == null && targetVideo == null)) {
            Toast.makeText(this, "请先选择人脸照片，以及目标照片或视频", Toast.LENGTH_SHORT).show()
            return
        }
        val allFaces = false
        val fast = false
        val fpsCap = 15
        val srcPhotos = sources
        val img = targetImage
        val vid = targetVideo
        val token = CancelToken()
        cancelToken = token

        busy = true
        eng.resetTiming()
        eng.setOcclusion(cbOcclusion.isChecked)
        eng.strictMode = cbStrict.isChecked
        eng.preciseLandmarks = cbPrecise.isChecked
        eng.refineEvery = if (fast) 3 else 1
        eng.adaptiveRefine = fast
        eng.fullDetectEvery = if (fast) 15 else 6
        eng.swapEvery = if (cbSkip.isChecked) 2 else 1
        cbNnapi.isEnabled = false
        spSwap.isEnabled = false
        btnStart.isEnabled = false
        btnStop.visibility = if (vid != null) View.VISIBLE else View.GONE
        btnPlay.visibility = View.GONE
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        lifecycleScope.launch {
            try {
                val t0 = SystemClock.elapsedRealtime()
                val identity: SourceIdentity = sourceIdentity ?: withContext(Dispatchers.Default) {
                    withContext(Dispatchers.Main) { tvStatus.text = "正在分析人脸照片…" }
                    eng.buildSource(srcPhotos)
                }
                sourceIdentity = identity

                if (vid != null) {
                    val file = withContext(Dispatchers.Default) {
                        VideoSwapProcessor.process(applicationContext, vid, eng, identity, allFaces, fpsCap, token) { p ->
                            runOnUiThread {
                                val eta = if (p.etaSeconds < 0) "计算中" else "${p.etaSeconds / 60}分${p.etaSeconds % 60}秒"
                                tvStatus.text = "视频换脸中 ${p.percent}%（已处理 ${p.frames} 帧，预计还需 $eta）\n" +
                                    "${eng.timingSummary()}\n${thermalText()}\n请保持应用在前台、屏幕常亮。"
                            }
                        }
                    }
                    tvStatus.text = "正在保存到相册…"
                    val saved = withContext(Dispatchers.IO) { ImageIO.saveVideoToGallery(applicationContext, file) }
                    lastVideoUri = saved
                    btnPlay.visibility = View.VISIBLE
                    val secs = (SystemClock.elapsedRealtime() - t0) / 1000
                    tvStatus.text = "视频完成：用时 ${secs / 60} 分 ${secs % 60} 秒；模型 $modelName。\n" +
                        "${eng.timingSummary()}\n已保存到相册 Movies/FaceSwap。"
                } else if (img != null) {
                    val result = withContext(Dispatchers.Default) {
                        withContext(Dispatchers.Main) { tvStatus.text = "正在换脸…" }
                        val r = eng.swap(img, identity, allFaces)
                        ImageIO.saveToGallery(applicationContext, r.bitmap)
                        r
                    }
                    val secs = (SystemClock.elapsedRealtime() - t0) / 1000.0
                    ivResult.setImageBitmap(result.bitmap)
                    val skipNote = if (result.skippedByGate > 0) {
                        "（有 ${result.skippedByGate} 张因角度过大被严格模式跳过，想强制换可取消勾选严格模式）"
                    } else ""
                    tvStatus.text = "完成：画面中 ${result.facesFound} 张脸，换了 ${result.facesSwapped} 张$skipNote；" +
                        "身份取自 ${identity.photosUsed}/${identity.photosTotal} 张照片；用时 ${"%.1f".format(secs)} 秒；" +
                        "模型 $modelName。\n${eng.timingSummary()}\n已保存到相册 Pictures/FaceSwap。"
                }
            } catch (e: Throwable) {
                tvStatus.text = "处理出错：${e.javaClass.simpleName}: ${e.message}"
            } finally {
                busy = false
                cbNnapi.isEnabled = true
                spSwap.isEnabled = true
                btnStart.isEnabled = true
                btnStop.visibility = View.GONE
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
        }
    }

    /** 电池温度 + 系统温控状态：处理越来越慢时，用来判断是不是手机发热降频。 */
    private fun thermalText(): String {
        val parts = ArrayList<String>()
        try {
            val i = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val t = i?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
            if (t > 0) parts.add("电池温度 ${"%.1f".format(t / 10.0)}°C")
        } catch (_: Throwable) {
        }
        if (Build.VERSION.SDK_INT >= 29) {
            try {
                val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
                val name = when (pm.currentThermalStatus) {
                    0 -> "正常"
                    1 -> "轻度发热"
                    2 -> "中度发热（已降频）"
                    3 -> "严重发热（明显降频）"
                    else -> "危险发热（强烈降频）"
                }
                parts.add("系统温控：$name")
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
