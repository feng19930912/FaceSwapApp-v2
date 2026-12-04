package com.local.faceswap

import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {
    private lateinit var tvStatus: TextView
    private lateinit var btnDownload: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        
        tvStatus = findViewById(R.id.tvStatus)
        btnDownload = findViewById(R.id.btnDownload)

        btnDownload.setOnClickListener {
            btnDownload.isEnabled = false
            tvStatus.text = "准备下载..."
            
            lifecycleScope.launch {
                try {
                    // 1. 下载
                    withContext(Dispatchers.IO) {
                        ModelDownloader.download(this@MainActivity) { msg ->
                            runOnUiThread { tvStatus.text = msg }
                        }
                    }
                    
                    // 2. 测试加载
                    tvStatus.text = "下载完成，正在进行加载测试（最长可能卡住10秒）..."
                    val report = withContext(Dispatchers.IO) {
                        ModelTester.testLoad(this@MainActivity)
                    }
                    tvStatus.text = report
                    
                } catch (e: Throwable) {
                    // 任何错误都在这里拦住，弹在屏幕上，绝不闪退
                    tvStatus.text = "出现错误：\n${e.message}"
                } finally {
                    btnDownload.isEnabled = true
                }
            }
        }
        
        // 隐藏其他按钮，先只做下载和测试
        findViewById<Button>(R.id.btnSelectFace).isEnabled = false
        findViewById<Button>(R.id.btnSelectVideo).isEnabled = false
        findViewById<Button>(R.id.btnStart).isEnabled = false
    }
}
