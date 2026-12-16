#pragma once
#include <QtWidgets>
#include <QtMultimedia>
#include <functional>

struct Clip {
    QString file, style="Normal", text;
    int start=0, end=0;
    bool skip=false;
    bool ready() const { return !skip && !text.trimmed().isEmpty(); }
};
constexpr int rate=44100;
inline int offset(int ms) {return int(qint64(ms)*rate/1000)*2;}
inline int duration(const QByteArray &pcm) {return int((pcm.size()*500LL+rate-1)/rate);}
inline QByteArray decode(const QString &file) {
    QProcess proc;
    proc.start(QCoreApplication::applicationDirPath()+"/ffmpeg.exe",
               {"-nostdin","-v","error","-protocol_whitelist","file,pipe","-i",file,
                "-vn","-map","0:a:0","-ar","44100","-ac","1","-t","601","-f","s16le","pipe:1"});
    if (!proc.waitForStarted()) throw QString("未找到可用的 ffmpeg.exe");
    if (!proc.waitForFinished(45000)) { proc.kill();proc.waitForFinished();throw QString("解码超时"); }
    auto bytes=proc.readAllStandardOutput();
    if (proc.exitCode() || bytes.size()<882 || bytes.size()%2) throw QString("无法解码音频或音频过短");
    if (duration(bytes)>600000) throw QString("单个文件超过 10 分钟，请先分段");
    return bytes;
}
inline void writeWave(const QString &filename,const Clip &c,const QByteArray &pcm) {
    int a=offset(c.start),b=c.end?std::min(offset(c.end),pcm.size()):pcm.size();
    if (a<0 || c.start<0 || c.end>duration(pcm) || b-a<882) throw QString("裁切区间无效");
    QFile file(filename);
    if (!file.open(QIODevice::WriteOnly|QIODevice::NewOnly)) throw file.errorString();
    QDataStream w(&file);
    w.setByteOrder(QDataStream::LittleEndian);
    w.writeRawData("RIFF",4);w<<quint32(36+b-a);w.writeRawData("WAVEfmt ",8);
    w<<quint32(16)<<quint16(1)<<quint16(1)<<quint32(rate)<<quint32(2*rate)<<quint16(2)<<quint16(16);
    w.writeRawData("data",4);w<<quint32(b-a);w.writeRawData(pcm.constData()+a,b-a);
    if (w.status()!=QDataStream::Ok || !file.flush()) throw QString("写入 WAV 失败");
}
inline bool validStyle(const QString &value) {
    static QRegularExpression safe(R"(\A[\p{L}\p{N}_-]{1,40}\z)");
    static QRegularExpression bad(R"(^(CON|PRN|AUX|NUL|COM\d|LPT\d|Neutral)$)",QRegularExpression::CaseInsensitiveOption);
    return safe.match(value).hasMatch() && !bad.match(value).hasMatch();
}
inline QString exportClips(const QVector<Clip> &clips,QString speaker,QString root,QString path,
                           const std::function<bool(int)> &step) {
    speaker=speaker.trimmed();
    if (speaker.isEmpty() || speaker.contains(QRegularExpression("[|\\r\\n]"))) return "请填写单个说话人名称，不能含竖线";
    if (QFileInfo::exists(path)) return "目标已存在，请使用新目录";
    QTemporaryDir tmp(QFileInfo(path).absolutePath()+"/.jp-export-XXXXXX");
    if (!tmp.isValid()) return "无法创建导出目录";
    QFile labels(tmp.filePath("esd.list"));
    if (!labels.open(QIODevice::WriteOnly)) return labels.errorString();
    int count=0;
    for (const auto &c:clips) {
        if (!c.ready()) continue;
        if (!step(count)) return "已取消，未写入成品";
        if (!validStyle(c.style) || c.text.contains(QRegularExpression("[|\\r\\n]")))
            return c.file+" 的风格名或台词无效，请检查竖线、换行或特殊符号";
        const auto relative=c.style+QString("/jp_%1.wav").arg(++count,5,10,QChar('0'));
        if (!QDir().mkpath(tmp.filePath("raw/"+c.style))) return "无法创建风格目录";
        try { writeWave(tmp.filePath("raw/"+relative),c,decode(root+"/"+c.file)); }
        catch (const QString &e) {return c.file+" · "+e;}
        auto line=(relative+"|"+speaker+"|JP|"+c.text.trimmed()+"\n").toUtf8();
        if (labels.write(line)!=line.size()) return labels.errorString();
    }
    if (!count) return "请先标注至少一条语音";
    if (!labels.flush()) return labels.errorString();
    labels.close();
    if (!step(count)) return "已取消，未写入成品";
    if (!QDir().rename(tmp.path(),path)) return "无法保存导出目录，请确认目录名未被使用";
    tmp.setAutoRemove(false);
    return {};
}

class Wave final: public QWidget {
    QVector<float> peaks;
    double anchor=0;
    double frac(int x) const {return qBound(0.,(x-10.)/qMax(1,width()-20),1.);}
public:
    double left=0,right=1,pos=-1;
    std::function<void(double,double)> changed;
    explicit Wave(QWidget *p=nullptr):QWidget(p) {setMinimumHeight(130); setCursor(Qt::CrossCursor);}
    void setPcm(const QByteArray &pcm) {
        peaks.clear();
        const auto *samples=reinterpret_cast<const qint16*>(pcm.constData());
        int n=pcm.size()/2,step=qMax(1,n/2600);
        for(int i=0;i<n;i+=step) {
            int m=0;
            for(int j=i;j<qMin(n,i+step);j++)m=qMax(m,qAbs(int(samples[j])));
            peaks.append(m/32768.f);
        }
        pos=-1; update();
    }
    void paintEvent(QPaintEvent*) override {
        QPainter p(this); int mid=height()/2,w=width()-20;
        p.fillRect(rect(),QColor("#101a23"));
        if (peaks.isEmpty()) return;
        p.fillRect(QRectF(10+w*left,0,w*(right-left),height()),QColor("#173539"));
        p.setPen(QColor("#254145"));
        for(int j=1;j<8;j++)p.drawLine(10+w*j/8,0,10+w*j/8,height());
        for(int x=0;x<w;x+=3) {
            int l=x*peaks.size()/w, r=qMin(peaks.size(),qMax(l+1,(x+3)*peaks.size()/w));
            float y=*std::max_element(peaks.cbegin()+l,peaks.cbegin()+r);
            int dy=qMax(1,int(std::sqrt(y)*(mid-12)));
            p.setPen(QPen(x>=w*left&&x<=w*right?QColor("#6addc2"):QColor("#445760"),2));
            p.drawLine(x+10,mid-dy,x+10,mid+dy);
        }
        for(double f:{left,right,pos}) if(f>=0) {
            p.setPen(QPen(f==pos?QColor("#ffd08d"):QColor("#b3fee5"),2));
            p.drawLine(int(w*f+10),0,int(w*f+10),height());
        }
    }
    void mousePressEvent(QMouseEvent *e) override {anchor=frac(e->x());}
    void mouseMoveEvent(QMouseEvent *e) override {
        if (e->buttons() & Qt::LeftButton) {
            auto x=frac(e->x());changed(qMin(x,anchor),qMax(x,anchor));
        }
    }
};
