package com.local.faceswap

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.widget.*
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

class MainActivity : AppCompatActivity() {
    private lateinit var tvStatus: TextView
    private lateinit var tvFaceCount: TextView
    private lateinit var tvModelStatus: TextView
    private lateinit var btnSelectFace: Button
    private lateinit var btnSelectVideo: Button
    private lateinit var btnStart: Button
    private lateinit var ivResult: ImageView
    private lateinit var progressBar: ProgressBar

    private var faceUris: List<Uri> = emptyList()
    private var videoUri: Uri? = null
    private var engine: SwapEngine? = null
    private var modelsReady = false

    private lateinit var importDet: ActivityResultLauncher<String>
    private lateinit var importArc: ActivityResultLauncher<String>
    private lateinit var importSwap: ActivityResultLauncher<String>

    private val pickFace = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (!uris.isNullOrEmpty()) {
            faceUris = uris
            tvFaceCount.text = "已选择 ${faceUris.size} 张人脸照片"
            checkReady()
        }
    }

    private val pickVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            videoUri = uri
            tvStatus.text = "已选目标视频"
            checkReady()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvStatus = findViewById(R.id.tvStatus)
        tvFaceCount = findViewById(R.id.tvFaceCount)
        tvModelStatus = findViewById(R.id.tvModelStatus)
        btnSelectFace = findViewById(R.id.btnSelectFace)
        btnSelectVideo = findViewById(R.id.btnSelectVideo)
        btnStart = findViewById(R.id.btnStart)
        ivResult = findViewById(R.id.ivResult)
        progressBar = findViewById(R.id.progressBar)

        importDet = registerForActivityResult(ActivityResultContracts.GetContent()) { uri -> importModel(uri, "det_10g.onnx") }
        importArc = registerForActivityResult(ActivityResultContracts.GetContent()) { uri -> importModel(uri, "w600k_r50.onnx") }
        importSwap = registerForActivityResult(ActivityResultContracts.GetContent()) { uri -> importModel(uri, "inswapper_128_fp16.onnx") }

        findViewById<Button>(R.id.btnImportDet).setOnClickListener { importDet.launch("*/*") }
        findViewById<Button>(R.id.btnImportArc).setOnClickListener { importArc.launch("*/*") }
        findViewById<Button>(R.id.btnImportSwap).setOnClickListener { importSwap.launch("*/*") }

        btnSelectFace.setOnClickListener { pickFace.launch("image/*") }
        btnSelectVideo.setOnClickListener { pickVideo.launch("video/*") }
        btnStart.setOnClickListener { runFirstFrameTest() }

        updateModelStatus()
    }

    private fun importModel(uri: Uri?, targetName: String) {
        if (uri == null) return
        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val destDir = File(filesDir, "models")
                    if (!destDir.exists()) destDir.mkdirs()
                    val input = contentResolver.openInputStream(uri) ?: error("无法打开文件")
                    input.use { inStream ->
                        FileOutputStream(File(destDir, targetName)).use { outStream ->
                            inStream.copyTo(outStream)
                        }
                    }
                }
                updateModelStatus()
            } catch (e: Throwable) {
                tvStatus.text = "导入失败：${e.message}"
            }
        }
    }

    private fun updateModelStatus() {
        val destDir = File(filesDir, "models")
        val det = File(destDir, "det_10g.onnx").exists()
        val arc = File(destDir, "w600k_r50.onnx").exists()
        val swp = File(destDir, "inswapper_128_fp16.onnx").exists()

        modelsReady = det && arc && swp
        tvModelStatus.text = "当前模型仓库：\n检测模型: ${if (det) "✅" else "❌"}\n特征模型: ${if (arc) "✅" else "❌"}\n换脸模型: ${if (swp) "✅" else "❌"}"
        btnSelectFace.isEnabled = modelsReady
        btnSelectVideo.isEnabled = modelsReady
        checkReady()
    }

    private fun checkReady() {
        btnStart.isEnabled = modelsReady && faceUris.isNotEmpty() && videoUri != null
    }

    private fun loadSafeBitmap(uri: Uri): Bitmap? {
        val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) }
        var sampleSize = 1
        val maxDim = maxOf(options.outWidth, options.outHeight)
        while (maxDim / sampleSize > 800) sampleSize *= 2
        val decodeOptions = BitmapFactory.Options().apply { inSampleSize = sampleSize }
        return contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, decodeOptions) }
    }

    // 🌟 绝对安全的单帧测试方法
    private fun runFirstFrameTest() {
        btnStart.isEnabled = false
        progressBar.visibility = android.view.View.VISIBLE
        progressBar.progress = 0
        tvStatus.text = "正在初始化引擎和提取特征..."

        lifecycleScope.launch {
            try {
                val avgFeature = withContext(Dispatchers.IO) {
                    if (engine == null) engine = SwapEngine(File(filesDir, "models").absolutePath)
                    val bitmaps = mutableListOf<Bitmap>()
                    for (uri in faceUris) {
                        loadSafeBitmap(uri)?.let { bitmaps.add(it) }
                    }
                    val feature = engine!!.getAvgFaceFeature(bitmaps)
                    bitmaps.forEach { it.recycle() }
                    feature
                }

                withContext(Dispatchers.Main) { tvStatus.text = "正在提取视频第一帧..." }

                val firstFrame = withContext(Dispatchers.IO) {
                    val retriever = android.media.MediaMetadataRetriever()
                    retriever.setDataSource(this@MainActivity, videoUri)
                    val frame = retriever.getFrameAtTime(0)
                    retriever.release()
                    frame ?: throw Exception("无法读取视频第一帧")
                }

                withContext(Dispatchers.Main) { tvStatus.text = "正在执行换脸推理..." }

                val (resultBmp, fps) = withContext(Dispatchers.IO) {
                    var bmp: Bitmap? = null
                    val startMs = System.currentTimeMillis()
                    val loopCount = 5
                    for (i in 0 until loopCount) {
                        bmp = engine!!.swapFrame(firstFrame, avgFeature)
                    }
                    val avgMs = (System.currentTimeMillis() - startMs) / loopCount.toFloat()
                    Pair(bmp, (1000 / avgMs).toInt())
                }

                withContext(Dispatchers.Main) {
                    progressBar.progress = 100
                    ivResult.setImageBitmap(resultBmp)
                    tvStatus.text = "🎉 第一帧测试成功！\n单次耗时：${(1000/fps)} ms\n理论帧率：$fps FPS\n\n如果此时脸完美换上了，请告诉我！"
                    resultBmp?.recycle()
                }

            } catch (e: Throwable) {
                tvStatus.text = "测试失败：\n${e.message}"
            } finally {
                progressBar.visibility = android.view.View.GONE
                checkReady()
            }
        }
    }
}
