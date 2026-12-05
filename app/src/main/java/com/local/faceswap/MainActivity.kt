package com.local.faceswap

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Bundle
import android.view.View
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

    private val pickFace =
        registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
            if (!uris.isNullOrEmpty()) {
                faceUris = uris
                tvFaceCount.text = "已选择 ${faceUris.size} 张换入的人脸照片"
                checkReady()
            }
        }

    private val pickVideo =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            if (uri != null) {
                videoUri = uri
                ivResult.setImageDrawable(null)
                tvStatus.text = "视频已选择，点击开始换脸。"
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

        importDet = registerForActivityResult(
            ActivityResultContracts.GetContent()
        ) { uri -> importModel(uri, "det_10g.onnx") }

        importArc = registerForActivityResult(
            ActivityResultContracts.GetContent()
        ) { uri -> importModel(uri, "w600k_r50.onnx") }

        importSwap = registerForActivityResult(
            ActivityResultContracts.GetContent()
        ) { uri -> importModel(uri, "inswapper_128_fp16.onnx") }

        findViewById<Button>(R.id.btnImportDet).setOnClickListener {
            importDet.launch("*/*")
        }
        findViewById<Button>(R.id.btnImportArc).setOnClickListener {
            importArc.launch("*/*")
        }
        findViewById<Button>(R.id.btnImportSwap).setOnClickListener {
            importSwap.launch("*/*")
        }

        btnSelectFace.setOnClickListener {
            pickFace.launch("image/*")
        }
        btnSelectVideo.setOnClickListener {
            pickVideo.launch("video/*")
        }

        btnStart.setOnClickListener {
            runFirstFrameTest()
        }

        updateModelStatus()
        checkReady()
    }

    private fun importModel(uri: Uri?, targetName: String) {
        if (uri == null) return

        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val modelDir = File(filesDir, "models")
                    if (!modelDir.exists() && !modelDir.mkdirs()) {
                        error("无法创建模型目录")
                    }

                    val input = contentResolver.openInputStream(uri)
                        ?: error("无法打开所选文件")

                    input.use { inputStream ->
                        FileOutputStream(File(modelDir, targetName)).use { output ->
                            inputStream.copyTo(output)
                        }
                    }
                }

                updateModelStatus()
                tvStatus.text = "模型导入完成。"
                Toast.makeText(
                    this@MainActivity,
                    "导入成功",
                    Toast.LENGTH_SHORT
                ).show()
            } catch (e: Throwable) {
                tvStatus.text = "导入失败：${e.message}"
            }
        }
    }

    private fun updateModelStatus() {
        val modelDir = File(filesDir, "models")
        val det = File(modelDir, "det_10g.onnx").exists()
        val arc = File(modelDir, "w600k_r50.onnx").exists()
        val swap = File(modelDir, "inswapper_128_fp16.onnx").exists()

        modelsReady = det && arc && swap

        tvModelStatus.text =
            "模型文件状态：\n" +
                "检测模型: ${if (det) "✅" else "❌"}\n" +
                "特征模型: ${if (arc) "✅" else "❌"}\n" +
                "换脸模型: ${if (swap) "✅" else "❌"}"

        btnSelectFace.isEnabled = modelsReady
        btnSelectVideo.isEnabled = modelsReady
        checkReady()
    }

    private fun checkReady() {
        btnStart.isEnabled =
            modelsReady && faceUris.isNotEmpty() && videoUri != null
    }

    private fun loadSafeBitmap(uri: Uri): Bitmap? {
        val bounds = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }

        contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, bounds)
        }

        var sampleSize = 1
        val maxDimension = maxOf(bounds.outWidth, bounds.outHeight)

        while (maxDimension / sampleSize > 800) {
            sampleSize *= 2
        }

        val options = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
        }

        return contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, options)
        }
    }
    private fun loadSafeBitmap(uri: Uri): Bitmap? {
    ...
    }
        private fun runFirstFrameTest() {
        btnStart.isEnabled = false
        progressBar.visibility = View.VISIBLE
        progressBar.isIndeterminate = false
        progressBar.progress = 10
        tvStatus.text = "正在初始化引擎并提取换入人脸特征..."

        lifecycleScope.launch {
            try {
                val avgFeature = withContext(Dispatchers.IO) {
                    if (engine == null) {
                        engine = SwapEngine(
                            File(filesDir, "models").absolutePath
                        )
                    }

                    val bitmaps = mutableListOf<Bitmap>()

                    for (uri in faceUris) {
                        val bitmap = loadSafeBitmap(uri)
                        if (bitmap != null) {
                            bitmaps.add(bitmap)
                        }
                    }

                    if (bitmaps.isEmpty()) {
                        error("无法读取换入的人脸照片")
                    }

                    val feature = engine!!.getAvgFaceFeature(bitmaps)

                    for (bitmap in bitmaps) {
                        if (!bitmap.isRecycled) {
                            bitmap.recycle()
                        }
                    }

                    feature
                }

                withContext(Dispatchers.Main) {
                    progressBar.progress = 40
                    tvStatus.text = "正在读取视频第一帧..."
                }

                val firstFrame = withContext(Dispatchers.IO) {
                    val retriever = MediaMetadataRetriever()

                    try {
                        retriever.setDataSource(
                            this@MainActivity,
                            videoUri
                        )

                        retriever.getFrameAtTime(
                            0,
                            MediaMetadataRetriever.OPTION_CLOSEST
                        ) ?: error("无法读取视频第一帧")
                    } finally {
                        retriever.release()
                    }
                }

                withContext(Dispatchers.Main) {
                    progressBar.progress = 70
                    tvStatus.text = "正在对第一帧执行换脸推理..."
                }

                val resultBitmap = withContext(Dispatchers.IO) {
                    engine!!.swapFrame(firstFrame, avgFeature)
                }

                withContext(Dispatchers.Main) {
                    progressBar.progress = 100
                    ivResult.setImageBitmap(resultBitmap)
                    tvStatus.text =
                        "第一帧换脸测试完成。后续处理整段视频前，请先验证这个画面。"

                    Toast.makeText(
                        this@MainActivity,
                        "第一帧处理完成",
                        Toast.LENGTH_LONG
                    ).show()
                }
            } catch (e: Throwable) {
                val exceptionName = e.javaClass.name
                val detail = e.message ?: "未知异常"
                val location = e.stackTrace
                    .take(4)
                    .joinToString("\n") { it.toString() }

                tvStatus.text =
                    "处理失败：\n【异常】$exceptionName\n" +
                        "【信息】$detail\n【位置】\n$location"

                Toast.makeText(
                    this@MainActivity,
                    "处理失败，请查看状态信息",
                    Toast.LENGTH_LONG
                ).show()
            } finally {
                progressBar.progress = 0
                progressBar.visibility = View.GONE
                checkReady()
            }
        }
    }
}
