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

    private fun runFirstFrameTest() {
        btnStart.isEnabled = false
        progressBar.visibility = android.view.View.VISIBLE
        progressBar.progress = 10
        tvStatus.text = "正在初始化引擎和提取特征..."
        Toast.makeText(this, "开始处理...", Toast.LENGTH_SHORT).show()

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

                withContext(Dispatchers.Main) { 
                    progressBar.progress = 40
                    tvStatus.text = "正在提取视频第一帧..." 
                }

                val firstFrame = withContext(Dispatchers.IO) {
                    val retriever = android.media.MediaMetadataRetriever()
                    retriever.setDataSource(this@MainActivity, videoUri)
                    val frame = retriever.getFrameAtTime(0)
                    retriever.release()
                    frame ?: throw Exception("无法读取视频第一帧，请换个视频试试")
                }

                withContext(Dispatchers.Main) { 
                    progressBar.progress = 70
                    tvStatus.text = "正在执行换脸推理..." 
                }

                val resultBmp = withContext(Dispatchers.IO) {
                    engine!!.swapFrame(firstFrame, avgFeature)
                }

                withContext(Dispatchers.Main) {
                    progressBar.progress = 100
                    ivResult.setImageBitmap(resultBmp)
                    tvStatus.text = "🎉 第一帧测试成功！请查看上方图片。"
                    Toast.makeText(this@MainActivity, "换脸成功！图片已显示", Toast.LENGTH_LONG).show()
                }

            } catch (e: Throwable) {
                // 🌟 核心：暴力打印出所有堆栈，这次绝对不可能是哑巴报错！
                val errMsg = "【异常类】${e.javaClass.name}\n【信息】${e.message}\n【位置】" +
                             e.stackTrace.take(4).joinToString("\n") { it.toString() }
                tvStatus.text = "测试失败：\n$errMsg"
                Toast.makeText(this@MainActivity, "出错啦！请截图看下方详细信息", Toast.LENGTH_LONG).show()
            } finally {
                progressBar.visibility = android.view.View.GONE
                checkReady()
            }
        }
    }
}

 
